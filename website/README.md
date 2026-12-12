# Website

The project's public site: a showcase of the model plus a live risk estimate. Built with Next.js (App Router).
Full explanation: [../docs/website.md](../docs/website.md).

```powershell
# terminal 1, from hdp_system/
.venv\Scripts\python.exe -m uvicorn src.api:app --port 8000

# terminal 2, from hdp_system/website/
npm install
npm run dev
```

Open http://localhost:3000.
