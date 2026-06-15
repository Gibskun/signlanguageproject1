import type { Metadata } from 'next'
import './globals.css'
import { Sora } from 'next/font/google'

const sora = Sora({
  subsets: ['latin'],
  weight: ['400', '500', '600', '700', '800'],
  display: 'swap',
});

export const metadata: Metadata = {
  title: 'BISINDO Translator - Real-time Sign Language',
  description: 'Real-time BISINDO sign language translator using AI',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="id">
      <body className={`${sora.className} bg-surface text-slate-900`}>{children}</body>
    </html>
  )
}
