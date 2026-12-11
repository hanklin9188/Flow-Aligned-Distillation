"""Arithmetic on preexisting manuscript transcriptions only; no experiments."""
from pathlib import Path
import json, statistics, math

ROOT=Path(__file__).resolve().parents[1]
def main():
    payload=json.loads((ROOT/'manuscript_reference/data/verified_results.json').read_text(encoding='utf8'))
    results=payload['results']; objectives=results['objectives']; seeds=results['fad_seeds']['rows']
    fad=next(row for row in objectives['rows'] if row[0]=='FAD')
    for index,name in enumerate(('commonsense','mmlu0','mmlu5'),1):
        values=[row[index] for row in seeds]
        mean=statistics.mean(values);sd=statistics.stdev(values)
        assert abs(mean-fad[1+2*(index-1)])<=0.0051
        assert abs(sd-fad[2+2*(index-1)])<=0.0051
        print(f'[ok] FAD {name}: {mean:.6f} +/- {sd:.6f} (sample SD of transcribed seed rows)')
    print('Objective summaries below are manuscript transcriptions, not raw-run verification:')
    print(' | '.join(objectives['columns']))
    for row in objectives['rows']: print(' | '.join(map(str,row)))

if __name__=='__main__':main()
