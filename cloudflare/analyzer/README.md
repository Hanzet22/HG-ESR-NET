# HG-ESR-NET Active Analyzer

Cloudflare Worker untuk menganalisis snapshot publik repo `Hanzet22/HG-ESR-NET`. Analyzer membaca metadata, tree, dan file kunci repo; model Clef menghasilkan keputusan terstruktur, sementara model teks menghasilkan temuan teknis. Modul ini terpisah dari runtime Python Real-ESRGAN dan situs utama `hg-esr-net`.

## Endpoint

- `GET /health` — status, repo target, serta model yang dikonfigurasi.
- `POST /analyze` — menjalankan analisis. Contoh:

```sh
curl -X POST 'https://hg-analyzer-active.farhanzet4.workers.dev/analyze' \
  -H 'content-type: application/json' \
  -d '{"focus":"Review inference reliability, model loading, and test coverage"}'
```

Request menerima `focus` opsional (maks. 400 karakter), `repo` opsional yang harus bernilai `Hanzet22/HG-ESR-NET`, dan `forceRefresh: true` untuk melewati cache. Response mencakup snapshot repo, status model utama/fallback, keputusan Clef, dan laporan analyzer. Hasil disimpan di `HG_ANALYZER_KV` selama lima menit; batas laju per IP adalah 10 permintaan/menit sebagai kontrol best-effort KV.

## Model

- Decision system:
  - Utama: `@cf/cloudflare/clef-2`
  - Fallback: `@cf/cloudflare/clef` (otomatis dipanggil bila `clef-2` gagal)
- Active analyzer:
  - Utama: `@cf/meta/llama-4-scout-17b-16e-instruct`
  - Fallback: `@cf/zai-org/glm-4.7-flash` (otomatis dipanggil bila `llama-4-scout` gagal)

## Binding dan deployment

Konfigurasi Wrangler memakai binding yang sama dengan Worker live:

- `AI` — Workers AI.
- `HG_ANALYZER_KV` — namespace KV `4971142a393f402dac9e0c9343149cd7`.

Dari direktori ini, setelah autentikasi Wrangler ke akun Cloudflare yang benar:

```sh
npx wrangler deploy --config wrangler.jsonc
```

Jangan menambahkan token GitHub/Cloudflare ke file. Repo yang dianalisis bersifat publik; input body hanya mengizinkan repo target tersebut. Rate limit KV bersifat best-effort karena KV eventually consistent.

## Test lokal

Memerlukan Node.js 18+; tidak membutuhkan dependency tambahan:

```sh
node --test tests/analyzer.test.mjs
```

## Referensi model

- [Clef 2](https://developers.cloudflare.com/workers-ai/models/clef-2/) — model keputusan utama (`choice`, `noul`, `score`).
- [Clef](https://developers.cloudflare.com/workers-ai/models/clef/) — model keputusan fallback.
- [Llama 4 Scout 17B](https://developers.cloudflare.com/workers-ai/models/llama-4-scout-17b-16e-instruct/) — model active analyzer utama.
- [GLM 4.7 Flash](https://developers.cloudflare.com/workers-ai/models/glm-4.7-flash/) — model active analyzer fallback.
