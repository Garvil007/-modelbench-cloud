"use client";

import { useId, useState } from "react";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

/**
 * A whole number between `min` and `max`. Reports null while the text is not
 * such a number, so a form can refuse to start instead of sending it.
 */
export function NumberField({
  label,
  hint,
  initial,
  min,
  max,
  onChange,
}: {
  label: string;
  hint?: string;
  initial: number;
  min: number;
  max: number;
  onChange: (value: number | null) => void;
}) {
  const id = useId();
  const [text, setText] = useState(String(initial));
  const isValid = parse(text, min, max) !== null;

  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <Label htmlFor={id}>{label}</Label>
      <Input
        id={id}
        type="number"
        inputMode="numeric"
        min={min}
        max={max}
        value={text}
        aria-invalid={!isValid}
        aria-describedby={`${id}-hint`}
        onChange={(event) => {
          setText(event.target.value);
          onChange(parse(event.target.value, min, max));
        }}
      />
      <p
        id={`${id}-hint`}
        className={`text-xs ${isValid ? "text-muted-foreground" : "text-destructive"}`}
      >
        {isValid
          ? hint
          : `Enter a whole number from ${min} to ${max.toLocaleString("en-US")}.`}
      </p>
    </div>
  );
}

function parse(text: string, min: number, max: number): number | null {
  const value = Number(text);
  return text.trim() && Number.isInteger(value) && value >= min && value <= max
    ? value
    : null;
}
