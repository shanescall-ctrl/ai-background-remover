# ai-background-remover

Next.js 14 app with:

- image upload
- canvas preview
- mask overlay
- lasso drawing tool
- export PNG
- Segment Anything integration
- ONNX Runtime WebGPU
- Tailwind UI

## Run

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

## Segment Anything models

Put your ONNX models in:

- `public/models/sam_encoder.onnx`
- `public/models/sam_decoder.onnx`

A MobileSAM ONNX pair is recommended.
