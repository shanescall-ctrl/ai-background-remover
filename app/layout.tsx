import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'AI Background Remover',
  description: 'Interactive background remover with SAM and ONNX Runtime WebGPU'
};

export default function RootLayout({
  children
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
