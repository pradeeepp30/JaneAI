import type { Metadata } from 'next';
import '@fontsource/instrument-serif/latin-400.css';
import '@fontsource-variable/hanken-grotesk';
import '@fontsource/ibm-plex-mono/latin-400.css';
import './theme.css';
import './globals.css';
export const metadata: Metadata = { title: 'JANE AI', description: 'Local image authenticity and digital forensics investigation.' };
export default function RootLayout({ children }: Readonly<{children: React.ReactNode}>) {
  return <html lang="en" suppressHydrationWarning><body>{children}</body></html>;
}
