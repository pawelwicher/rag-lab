import { Component, computed, signal, viewChildren } from '@angular/core';
import { LabColumn } from './lab-column';

@Component({
  selector: 'app-root',
  imports: [LabColumn],
  template: `
    <form (submit)="ask(input.value); $event.preventDefault()">
      <input #input placeholder="Pytanie o tekst z data/test.txt, np. Kim byli sofiści?" />
      <button>Porównaj</button>
      <button type="button" (click)="addColumn()">+ kolumna</button>
    </form>

    <main>
      @for (column of columns(); track column.id) {
        <lab-column
          [question]="question()"
          [preset]="column.preset"
          [shared]="shared()"
          (remove)="removeColumn(column.id)"
        />
      }
    </main>
  `,
  styles: `
    form { display: flex; gap: 8px; margin-bottom: 16px; }
    input { flex: 1; padding: 8px; font-size: 16px; }
    main { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 12px; align-items: start; }
  `,
})
export class App {
  /** Wysłane pytanie – kolumny ruszają dopiero po "Porównaj", a nie przy każdym znaku w polu. */
  protected readonly question = signal<{ text: string } | undefined>(undefined);

  protected readonly columns = signal([
    { id: 1, preset: 'basic' },
    { id: 2, preset: 'hyde' },
    { id: 3, preset: 'rag_fusion' },
  ]);
  private nextId = 4;

  /** Fragmenty znalezione przez co najmniej dwie kolumny. */
  private readonly labColumns = viewChildren(LabColumn);
  protected readonly shared = computed(() => {
    const ids = this.labColumns().flatMap((column) => column.chunkIds());
    return new Set(ids.filter((id, i) => ids.indexOf(id) !== i));
  });

  protected ask(text: string) {
    if (text.trim()) this.question.set({ text: text.trim() });
  }

  protected addColumn() {
    this.columns.update((columns) => [...columns, { id: this.nextId++, preset: 'basic' }]);
  }

  protected removeColumn(id: number) {
    this.columns.update((columns) => columns.filter((column) => column.id !== id));
  }
}
