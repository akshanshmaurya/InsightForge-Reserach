# InsightForge-Reserach

## Offline jury demonstration

From the repository root, reuse the English rankings in the existing local export
and build a preview without running any models:

```powershell
backend\.venv\Scripts\python.exe -u backend\scripts\export_demo_data.py --snapshot-id pool_dev --from-demo demo\insightforge_demo.html --output demo\insightforge_jury_preview.html
```

This command uses the existing backend virtual environment, the previous local
demo export, and the checked-in EB-NeRD summary, manifest, score and run CSVs, and
figures. If you need to rebuild the English rankings from scratch, use the
[exporter setup](backend/scripts/README.md#regenerating-the-offline-demo) for the
local SQLite pool, embedding model, and configured cache-only LLM provider and model.

Double-click `demo\insightforge_jury_preview.html` to check an export before
replacing `demo\insightforge_demo.html`. Double-click the final file to present.
Project, Try the prototype, Research findings, and Technical reference all work
directly from the file, including preset comparisons, observed cases, filters,
figures, and deep links. Presentation requires only a browser. Python, Ollama,
and a server are unnecessary. English LLM scores come from the saved cache.

The jury website is maintained in `backend/app/static/demo/`. The former
`frontend/` Vite entry and lint config referenced source that was absent.
The local compiled bundle is separate from the offline jury website.
