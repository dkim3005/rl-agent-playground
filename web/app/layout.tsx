import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RL Agent Playground",
  description: "Watch a DQN agent train on CartPole-v1 in real time",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <head />
      <body>{children}</body>
    </html>
  );
}
