export default function DataPage() {
  const { html, sections } = __REFERENCE__;
  return (
    <article>
      <h1>Benchmark datasets and models</h1>
      <div className="jumps">
        {sections.map((s, i) => (
          <button key={s} onClick={() => document.getElementById("section-" + i)?.scrollIntoView()}>
            {s}
          </button>
        ))}
      </div>
      {/* Only the versioned README, rendered at build time with HTML disabled. */}
      <div className="prose" dangerouslySetInnerHTML={{ __html: html }} />
    </article>
  );
}
