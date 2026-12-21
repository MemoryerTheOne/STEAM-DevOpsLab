import { CommonModule } from '@angular/common';
import { Component, OnInit } from '@angular/core';
import { FormsModule } from '@angular/forms';

interface MetricCard {
  label: string;
  value: string;
  delta: string;
  trend: 'up' | 'down';
}

interface SequenceItem {
  id: number;
  name: string;
  category: string;
  type: 'keep' | 'delete' | 'insert';
}

interface Recommendation {
  rank: number;
  name: string;
  category: string;
  score: number;
  confidence: string;
}

interface CorrectionAction {
  kind: 'keep' | 'delete' | 'insert';
  label: string;
  item: string;
  note: string;
}

interface AblationRow {
  variant: string;
  hr5: number;
  hr10: number;
  mrr5: number;
  mrr10: number;
  runtime_sec: number;
}

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './app.component.html',
  styleUrls: ['./app.component.css']
})
export class AppComponent implements OnInit {
  datasets = ['Beauty'];
  selectedDataset = 'Beauty';
  rounds = 3;
  rollback = true;
  popAware = true;
  graphCheck = true;
  seqIdx = 0;
  loading = false;
  modeLabel = 'STEAM lite CPU Backend';

  metrics: MetricCard[] = [];
  sequence: SequenceItem[] = [];
  correctedActions: CorrectionAction[] = [];
  recommendations: Recommendation[] = [];
  ablations: AblationRow[] = [];
  roundStats: any[] = [];

  performance = [
    { label: 'Keep ratio', value: 100, color: '#4fd1c5' },
    { label: 'Delete ratio', value: 0, color: '#f56565' },
    { label: 'Insert ratio', value: 0, color: '#8b5cf6' }
  ];

  insightSummary = 'Loading STEAM lite backend results...';

  ngOnInit(): void {
    this.loadInitialResults();
  }

  async loadInitialResults(): Promise<void> {
    this.loading = true;
    try {
      const resp = await fetch('/api/results');
      if (!resp.ok) throw new Error('Request failed');
      const data = await resp.json();
      if (data.mode) {
        this.modeLabel = data.mode;
      }
      if (Array.isArray(data.ablations) && data.ablations.length > 0) {
        this.ablations = data.ablations;
        const seqRb = data.ablations.find((a: AblationRow) => a.variant.includes('Seq-Level')) || data.ablations[0];
        this.metrics = [
          { label: 'HR@5 (99 neg)', value: seqRb.hr5.toFixed(4), delta: seqRb.variant, trend: 'up' },
          { label: 'HR@10 (99 neg)', value: seqRb.hr10.toFixed(4), delta: 'Beauty lite', trend: 'up' },
          { label: 'MRR@5 (99 neg)', value: seqRb.mrr5.toFixed(4), delta: 'R=3 vs R=1', trend: 'up' },
          { label: 'MRR@10 (99 neg)', value: seqRb.mrr10.toFixed(4), delta: `${seqRb.runtime_sec.toFixed(2)}s`, trend: 'up' }
        ];
      }
      if (data.initial_inference) {
        this.applyInferenceResult(data.initial_inference);
      }
    } catch (err) {
      this.insightSummary = 'Backend API not reachable; ensure server.py is running.';
    } finally {
      this.loading = false;
    }
  }

  async runCorrection(): Promise<void> {
    this.loading = true;
    try {
      const resp = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset: this.selectedDataset,
          rounds: this.rounds,
          rollback: this.rollback,
          pop_aware: this.popAware,
          graph_check: this.graphCheck,
          seq_idx: this.seqIdx
        })
      });
      if (!resp.ok) throw new Error('Request failed');
      const data = await resp.json();
      this.applyInferenceResult(data);
    } catch {
      this.insightSummary = 'Correction failed. Check the PHP API and model service.';
    } finally {
      this.loading = false;
    }
  }

  private applyInferenceResult(data: any): void {
    this.sequence = data.sequence || [];
    this.recommendations = data.recommendations || [];
    this.roundStats = data.round_stats || [];

    const dist = data.distribution || { keep: 100, delete: 0, insert: 0 };
    this.performance = [
      { label: 'Keep ratio', value: dist.keep, color: '#4fd1c5' },
      { label: 'Delete ratio', value: dist.delete, color: '#f56565' },
      { label: 'Insert ratio', value: dist.insert, color: '#8b5cf6' }
    ];

    this.correctedActions = this.roundStats.map((rs: any) => ({
      kind: rs.edits_rolled_back > 0 ? 'delete' : (rs.edits_accepted > 0 ? 'insert' : 'keep'),
      label: `Round ${rs.round}`,
      item: `${rs.edits_accepted} accepted / ${rs.edits_rolled_back} rolled back`,
      note: `Changed ${rs.num_changed}/${rs.num_seqs} seq (${(rs.pct_changed || 0).toFixed(1)}%) in ${(rs.runtime_sec * 1000).toFixed(1)} ms`
    }));

    this.insightSummary =
      `Ran ${data.mode} on ${data.dataset} (test user #${this.seqIdx + 1}, target Item #${data.target_item}) in ${data.runtime_ms} ms. ` +
      `Raw length: ${data.raw_sequence?.length || 0} → Corrected length: ${data.corrected_sequence?.length || 0}.`;
  }
}
