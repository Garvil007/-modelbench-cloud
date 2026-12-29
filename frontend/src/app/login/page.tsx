import type { Metadata } from "next";
import { LoginForm } from "@/components/auth/login-form";

export const metadata: Metadata = { title: "Sign in · ModelBench Cloud" };

export default function LoginPage() {
  return (
    <main className="flex min-h-svh flex-1 items-center justify-center p-6">
      <LoginForm />
    </main>
  );
}
