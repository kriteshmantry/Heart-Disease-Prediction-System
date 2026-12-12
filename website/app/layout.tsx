import type { Metadata } from "next";
import { Archivo } from "next/font/google";
import "./globals.css";

// One family, used at two widths: condensed for headlines and readouts, normal for reading.
const archivo = Archivo({ subsets: ["latin"], axes: ["wdth"], variable: "--font-archivo" });

export const metadata: Metadata = {
  title: "Heart Disease Prediction System",
  description:
    "Estimate heart disease risk from 13 routine clinical measurements, with an explanation of what drove the estimate.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={archivo.variable}>
      <body>{children}</body>
    </html>
  );
}
