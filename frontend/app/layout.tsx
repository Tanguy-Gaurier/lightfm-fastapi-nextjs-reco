import "./globals.css";

export const metadata = {
  title: "Reco Engine Demo",
  description: "RetailRocket hybrid recommender demo",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="fr">
      <body>{children}</body>
    </html>
  );
}
