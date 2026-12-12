// Copies the model results from ../reports into the site. Runs before dev and build.
// The copies are committed, so a build without ../reports (e.g. a host that only sees website/) still works.
import { cpSync, existsSync, mkdirSync } from "node:fs";

const src = new URL("../../reports/", import.meta.url);
if (!existsSync(src)) {
  console.log("sync-data: ../reports not found, using the committed copies");
  process.exit(0);
}
mkdirSync(new URL("../data/", import.meta.url), { recursive: true });
for (const f of ["metrics.json", "cv_results.json"]) {
  cpSync(new URL(f, src), new URL(`../data/${f}`, import.meta.url));
}
for (const f of ["confusion_matrix.png", "roc_pr_curves.png", "shap_summary.png"]) {
  cpSync(new URL(`figures/${f}`, src), new URL(`../public/figures/${f}`, import.meta.url));
}
console.log("sync-data: copied metrics and figures");
