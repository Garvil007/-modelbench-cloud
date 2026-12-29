import Link from "next/link";
import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <main className="flex min-h-svh flex-1 flex-col items-center justify-center gap-4 p-6 text-center">
      <div className="flex flex-col gap-1">
        <h1 className="text-lg font-semibold">Page not found</h1>
        <p className="text-sm text-muted-foreground">The address may be wrong or out of date.</p>
      </div>
      <Button render={<Link href="/" />} nativeButton={false}>
        Go to overview
      </Button>
    </main>
  );
}
