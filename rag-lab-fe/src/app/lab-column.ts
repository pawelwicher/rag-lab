import { DecimalPipe, SlicePipe } from '@angular/common';
import { Component, computed, input, model, output, resource, ResourceStreamItem, signal } from '@angular/core';
import { PRESETS, QUEUED, Run, runLab } from './lab';

/** Jedna kolumna = jedno pytanie przepuszczone przez jeden preset. */
@Component({
  selector: 'lab-column',
  imports: [DecimalPipe, SlicePipe],
  template: `
    <header>
      <select #select (change)="preset.set(select.value)">
        @for (name of presetNames; track name) {
          <option [value]="name" [selected]="name === preset()">{{ name }}</option>
        }
      </select>
      <button (click)="remove.emit()" title="Usuń kolumnę">×</button>
    </header>
    <p class="muted">{{ about() }}</p>

    @if (run.error(); as error) {
      <p class="error">{{ error.message }}</p>
      <button (click)="run.reload()">Ponów</button>
    } @else if (run.hasValue()) {
      @let r = run.value();
      <p class="muted">
        @switch (r.status) {
          @case ('queued') { czeka w kolejce… }
          @case ('running') { {{ r.seconds | number: '1.1-1' }} s… }
          @case ('done') { {{ r.seconds | number: '1.1-1' }} s · tokeny we/wy: {{ r.tokens?.input ?? 0 }} / {{ r.tokens?.output ?? 0 }} }
        }
      </p>

      <ol class="steps">
        @for (step of r.steps; track $index) {
          <li>{{ step.node }} <small>{{ step.seconds | number: '1.1-1' }} s</small></li>
        }
      </ol>

      @if (r.queries.length) {
        <h3>Zapytania do indeksu</h3>
        <ol>
          @for (query of r.queries; track $index) { <li>{{ query }}</li> }
        </ol>
      }

      @if (r.answer) {
        <h3>Odpowiedź</h3>
        <p class="answer">{{ r.answer }}</p>
      }

      @if (r.context.length) {
        <!-- numeracja listy = numery [n] w odpowiedzi -->
        <h3>Fragmenty</h3>
        <ol>
          @for (chunk of r.context; track chunk.id) {
            <li [class.shared]="shared().has(chunk.id)">
              <small>score {{ chunk.score | number: '1.3-3' }} · {{ chunk.found_by.join(', ') }}</small>
              {{ chunk.text | slice: 0 : 200 }}…
            </li>
          }
        </ol>
      }

      @if (r.rejected.length) {
        <p class="muted">Odrzucone przez grader: {{ r.rejected.length }}</p>
      }
    }
  `,
  styles: `
    :host { display: block; padding: 12px; border: 1px solid #ddd; border-radius: 8px; background: #fff; }
    header { display: flex; justify-content: space-between; }
    h3 { margin: 14px 0 4px; font-size: 14px; }
    ol { margin: 0; padding-left: 22px; }
    li { margin-bottom: 6px; }
    .steps li { display: inline-block; margin-right: 10px; }
    .steps { padding: 0; list-style: none; }
    .answer { white-space: pre-wrap; }
    .shared { background: #fff3c4; }
    .muted, small { color: #777; font-size: 13px; }
    .error { color: #c00; }
  `,
})
export class LabColumn {
  /** Wysłane pytanie (z App). Obiekt, nie string – ten sam tekst wysłany drugi raz to nowa wartość. */
  readonly question = input<{ text: string }>();
  /** Preset kolumny: startowy z App, potem zmieniany w <select>. */
  readonly preset = model.required<string>();
  /** Id fragmentów, które znalazła więcej niż jedna kolumna – podświetlamy je. */
  readonly shared = input(new Set<string>());
  readonly remove = output();

  protected readonly presetNames = Object.keys(PRESETS);
  protected readonly about = computed(() => PRESETS[this.preset()].about);

  /**
   * Gdy zmieni się params (nowe pytanie albo inny preset), resource przerywa poprzedni
   * przebieg (abortSignal) i woła stream od nowa. params = undefined → nic nie robi.
   */
  protected readonly run = resource({
    params: () => {
      const question = this.question();
      return question && { question: question.text, settings: PRESETS[this.preset()].settings };
    },
    stream: async ({ params, abortSignal }) => {
      // Zamieniamy async generator z lab.ts na sygnał, który czyta resource.
      const result = signal<ResourceStreamItem<Run>>({ value: QUEUED });
      (async () => {
        try {
          for await (const run of runLab(params.question, params.settings, abortSignal)) {
            result.set({ value: run });
          }
        } catch (error) {
          if (!abortSignal.aborted) result.set({ error: error as Error });
        }
      })();
      return result;
    },
  });

  /** Dla App: które fragmenty znalazła ta kolumna. */
  readonly chunkIds = computed(() => (this.run.hasValue() ? this.run.value().context.map((c) => c.id) : []));
}
