// ==========================================================
// web/src/Failed.tsx
// ==========================================================
// Shown in place of a section whose data did not arrive.

// ------------------------------------------
// Failed
// ------------------------------------------
// Says what is missing and offers to fetch it again.
export default function Failed({ what, onRetry }: { what: string; onRetry: () => void }) {
  return (
    <div className="failed plate" role="alert">
      <p>{what} could not be loaded.</p>
      <button type="button" className="button solid" onClick={onRetry}>
        Try again
      </button>
    </div>
  );
}
