import type { Metadata } from 'next';
import '@fontsource-variable/space-grotesk';
import '@fontsource-variable/inter';
import '@fontsource-variable/jetbrains-mono';
import './theme.css';
import './globals.css';
import './workstation.css';
import './industrial.css';
import './session.css';
const title = 'JANE AI | Digital Forensics Workstation';
const description = 'Inspect image origin, local editing evidence and provenance in a local forensic workstation.';
export const metadata: Metadata = {
  title, description,
  metadataBase: new URL('http://localhost:3000'),
  robots: { index:false, follow:false, noarchive:true },
  openGraph: { title, description, type:'website' },
  twitter: { card:'summary_large_image', title, description },
};
export default function RootLayout({ children }: Readonly<{children: React.ReactNode}>) {
  return <html lang="en" suppressHydrationWarning><body>{children}</body></html>;
}
