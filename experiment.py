"""Reproducible four-neighbour shortest-path experiment (Python 3.10+)."""
import argparse
import csv
import heapq
import json
import random
from collections import deque
from itertools import count
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns


def neighbors(cell, size, walls):
    r, c = cell
    for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
        nxt = r + dr, c + dc
        if 0 <= nxt[0] < size and 0 <= nxt[1] < size and nxt not in walls:
            yield nxt


def search(size, walls, astar):
    start, goal = (0, 0), (size - 1, size - 1)
    order = count()
    distance = {start: 0}
    parent = {}
    visited = set()
    queue = [(0, next(order), 0, start)]
    while queue:
        _, _, cost, cell = heapq.heappop(queue)
        if cost != distance[cell]:
            continue
        visited.add(cell)
        if cell == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1], visited
        for nxt in neighbors(cell, size, walls):
            candidate = cost + 1
            if candidate < distance.get(nxt, float("inf")):
                distance[nxt] = candidate
                parent[nxt] = cell
                estimate = goal[0] - nxt[0] + goal[1] - nxt[1] if astar else 0
                heapq.heappush(queue, (candidate + estimate, next(order), candidate, nxt))
    return [], visited


def reference_distance(size, walls):
    queue = deque([((0, 0), 0)])
    seen = {(0, 0)}
    while queue:
        cell, steps = queue.popleft()
        if cell == (size - 1, size - 1):
            return steps
        for nxt in neighbors(cell, size, walls):
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, steps + 1))
    return -1


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def svg(path, width, height, elements):
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="sans-serif"><rect width="100%" height="100%" fill="white"/>'
                    + "".join(elements) + "</svg>", encoding="utf-8")


def case_plot(path, size, walls, results, row):
    elements = [f'<text x="16" y="22">seed {row["map_seed"]} | density {row["density_pct"]}% | shortest distance {row["distance"]}</text>']
    for index, name in enumerate(("Dijkstra", "A*")):
        route, seen = results[index]
        x = 16 + index * 334
        elements.append(f'<text x="{x}" y="50">{name} | expanded {len(seen)}</text>')
        elements.append(f'<svg x="{x}" y="60" width="310" height="310" viewBox="0 0 {size} {size}"><rect width="100%" height="100%" fill="#eeeeee"/>')
        for cells, color in ((walls, "#303945"), (seen, "#8ecae6"), (route, "#eb751b"), ([route[0],route[-1]], "#217244")):
            for r, c in cells:
                elements.append(f'<rect x="{c}" y="{r}" width="1" height="1" fill="{color}"/>')
        elements.append("</svg>")
    svg(path, 670, 390, elements)


def box_plot(path, groups):
    elements = ['<text x="15" y="22">Expanded nodes saved (%) | reachable maps</text>']
    for i, value in enumerate(range(0, 101, 25)):
        y = 245 - i * 50
        elements.append(f'<text x="8" y="{y}">{value}</text><path d="M40 {y}h330" stroke="#ddd"/>')
    for i, (density, values) in enumerate(groups.items()):
        x = 95 + 105 * i
        elements.append(f'<text x="{x-25}" y="272">{density}%</text><text x="{x-25}" y="292">n={len(values)}</text>')
        if values:
            quartiles = quantiles(values, n=4, method="inclusive") if len(values)>1 else values*3
            lo, q1, mid, q3, hi = [245 - 2*v for v in (min(values), *quartiles, max(values))]
            elements.append(f'<path d="M{x} {hi}V{lo} M{x-8} {hi}h16 M{x-8} {lo}h16" stroke="#333"/><rect x="{x-20}" y="{q3}" width="40" height="{q1-q3}" fill="#98cce3" stroke="#333"/><path d="M{x-20} {mid}h40" stroke="#bd4f00" stroke-width="3"/>')
    svg(path, 390, 305, elements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument("--trials", type=int, default=50, help="maps per density")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.size < 2 or args.trials < 1:
        parser.error("size >= 2 and trials >= 1 required")
    args.out.mkdir(parents=True, exist_ok=False)
    master = random.Random(args.seed)
    size = args.size
    rows, summaries, groups, examples = [], [], {}, {}
    for density in (10, 20, 30):
        values = groups[density] = []
        for trial in range(1, args.trials + 1):
            seed = master.getrandbits(64)
            cells = random.Random(seed).sample(range(1, size*size-1), round(size*size*density/100))
            walls = {divmod(cell, size) for cell in cells}
            results, elapsed = {}, {}
            for algorithm in ((0, 1) if trial % 2 else (1, 0)):
                start = perf_counter_ns()
                result = search(size, walls, algorithm)
                elapsed[algorithm] = (perf_counter_ns() - start) / 1e6
                results[algorithm] = result
            distance = reference_distance(size, walls)
            for route, _ in results.values():
                if len(route)-1 != distance or any(b not in neighbors(a, size, walls) for a,b in zip(route, route[1:])):
                    raise RuntimeError(f"Invalid route on seed {seed}")
            d, a = (len(results[i][1]) for i in (0, 1))
            saved = 100*(1-a/d) if distance >= 0 else None
            row = dict(density_pct=density, trial=trial, map_seed=str(seed), distance=distance,
                       dijkstra_nodes=d, astar_nodes=a, saved_pct=saved,
                       dijkstra_ms=elapsed[0], astar_ms=elapsed[1])
            rows.append(row)
            if saved is not None:
                values.append(saved)
                for key, better in (("least", min), ("most", max)):
                    if key not in examples or better(saved, examples[key]) != examples[key]:
                        examples[key] = saved
                        case_plot(args.out/f"case_{key}.svg", size, walls, results, row)
        summaries.append(dict(density_pct=density, total=args.trials, reachable=len(values),
                              reachable_pct=100*len(values)/args.trials,
                              median_saved_pct=median(values) if values else None))
    write_csv(args.out/"trials.csv", rows)
    write_csv(args.out/"summary.csv", summaries)
    box_plot(args.out/"savings.svg", groups)
    import platform
    metadata = dict(size=size, trials_per_density=args.trials, seed=args.seed,
                    python=platform.python_version(), platform=platform.platform(), processor=platform.processor())
    (args.out/"config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Verified {len(rows)} maps. Output: {args.out.resolve()}")


if __name__ == "__main__":
    main()
