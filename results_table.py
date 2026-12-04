import argparse
import ast
import csv
import glob
import os


def parse_dict_lines(filepath):
    rows = []
    if not os.path.exists(filepath):
        return rows
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('{') and line.endswith('}'):
                rows.append(ast.literal_eval(line))
    return rows


def main():
    parser = argparse.ArgumentParser(description='Aggregate STEAM / multi-round results into CSV')
    parser.add_argument('--result_dirs', type=str, nargs='+', required=True, help='Directories containing test_result_modified.txt')
    parser.add_argument('--out_csv', type=str, default='results_summary.csv', help='Output CSV file path')
    args = parser.parse_args()

    fieldnames = [
        'run_dir', 'epoch', 'recall@5', 'recall@10', 'recall@20',
        'mrr@5', 'mrr@10', 'mrr@20', 'sum',
    ]
    all_rows = []
    for d in args.result_dirs:
        for path in sorted(glob.glob(os.path.join(d, 'test_result_modified.txt'))):
            parsed = parse_dict_lines(path)
            if not parsed:
                continue
            best = max(parsed, key=lambda r: r.get('sum', 0.0))
            row = {'run_dir': d}
            for k in fieldnames[1:]:
                row[k] = best.get(k, '')
            all_rows.append(row)

    with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f'Wrote {len(all_rows)} rows to {args.out_csv}')


if __name__ == '__main__':
    main()
