// Escape text before inserting it into HTML. Program code, prompts, LLM
// responses, metric names and artifacts all come from the run and must be
// shown as text, never interpreted as markup.
export function escapeHtml(str) {
    if (str === undefined || str === null) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}
