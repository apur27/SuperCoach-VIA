/** A share of a whole as a small bar. The number is always printed beside it, so the bar is decoration. */
export function Bar({ share }: { share: number }) {
  return (
    <svg className="bar" viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true" focusable="false">
      <rect className="bar-track" width="100" height="8" />
      <rect className="bar-fill" width={Math.max(0, Math.min(1, share)) * 100} height="8" />
    </svg>
  );
}
