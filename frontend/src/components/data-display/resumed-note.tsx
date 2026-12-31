/** Tells apart a run that was measured in one go and one that was continued. */
export function ResumedNote({ attempt }: { attempt: number }) {
  if (attempt <= 1) return null;
  return (
    <p className="text-xs text-muted-foreground">
      Its worker stopped {attempt === 2 ? "once" : `${attempt - 1} times`}, and another
      one continued after the last finished step. Finished steps were not measured again.
    </p>
  );
}
