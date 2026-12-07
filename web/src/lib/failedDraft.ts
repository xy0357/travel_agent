export function isFailedRunStatus(status?: string | null): boolean {
  return status === "failed" || status === "timeout" || status === "cancelled";
}

const FAILURE_PREFIX_RE = /^(?:行程尚未通过校验|局部修订超时)/;
const GENERATED_TAIL_RE = /\n{1,2}行程已生成：[\s\S]*$/;
const BARE_GENERATED_RE = /^行程已生成：[\s\S]*$/;

export function sanitizeFailedAssistantAnswer(
  content: string,
  isFailed: boolean,
): string {
  const trimmed = content.trim();
  if (!trimmed) return content;
  if (FAILURE_PREFIX_RE.test(trimmed)) {
    return trimmed.replace(GENERATED_TAIL_RE, "").trimEnd();
  }
  if (isFailed) {
    if (BARE_GENERATED_RE.test(trimmed)) {
      return "行程未能通过校验，未生成可交付方案，请点击「重试原需求」重新生成。";
    }
    return trimmed.replace(GENERATED_TAIL_RE, "").trimEnd();
  }
  return content;
}
