# HG-ESR-NET Active Analyzer

Cloudflare Worker untuk menganalisis snapshot publik repo `Hanzet22/HG-ESR-NET`. Analyzer membaca metadata, tree, dan file kunci repo; model Clef menghasilkan keputusan terstruktur, sementara Mistral menghasilkan temuan teknis. Modul ini terpisah dari runtime Python Real-ESRGAN dan tidak mengubah perilaku inferensi gambar.

## Endpoint

- `GET /health` — status, repo target, serta model yang dikonfigurasi.
- `POST /analyze` — menjalankan analisis. Contoh:

```sh
curl -X POST 'https://hg-analyzer-active.farhanzet4.workers.dev/analyze' \
  -H 'content-type: application/json' \
  -d '{"focus":"Review inference reliability, model loading, and test coverage"}'
```

Request menerima `focus` opsional (maks. 400 karakter), `repo` opsional yang harus bernilai `Hanzet22/HG-ESR-NET`, dan `forceRefresh: true` untuk melewati cache. Response mencakup snapshot repo, hasil/ status setiap model, keputusan Clef, dan laporan Mistral. Hasil disimpan di `HG_ANALYZER_KV` selama lima menit; batas laju per IP adalah 10 permintaan/menit sebagai kontrol best-effort KV.

## Model

- Decision system: `@cf/cloudflare/clef-omni` dan `@cf/cloudflare/clef-2`, menggunakan API pertanyaan bertipe `choice`, `noul`, dan `score`.
- Active analyzer utama: `@cf/mistralai/mistral-small-3.1-24b-instruct`.
- Verifier yang diminta: `@cf/mistral/mistral-7b-instruct-v0.1`.

**Catatan kompatibilitas:** katalog dokumentasi Workers AI Cloudflare saat ini menyatakan `mistral-7b-instruct-v0.1` deprecated/removed/not found. Worker tetap mencoba ID yang diminta, mengembalikan status modelnya, dan menyelesaikan permintaan bila model Mistral Small 3.1 berhasil. Dengan demikian, hasil v0.1 tidak akan muncul hingga Cloudflare menyediakan kembali model itu atau maintainer memilih ID pengganti yang tersedia.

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

- [Clef-omni](https://developers.cloudflare.com/workers-ai/models/clef-omni/) — state/questions dan dukungan multimodal.
- [Clef 2](https://developers.cloudflare.com/workers-ai/models/clef-2/) — API keputusan `choice`, `noul`, dan `score`.
- [Mistral Small 3.1 24B Instruct](https://developers.cloudflare.com/workers-ai/models/mistral-small-3.1-24b-instruct/) — model analyzer teks yang tersedia.
- [Mistral 7B Instruct v0.1](https://developers.cloudflare.com/workers-ai/models/mistral-7b-instruct-v0.1/) — katalog saat ini menyatakan model deprecated, removed, atau not found.
