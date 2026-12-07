import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { safeMarkdownHref, safeMarkdownImageSrc } from "../lib/safeHref";

export { safeMarkdownHref, safeMarkdownImageSrc };

export default function MarkdownContent({ content }: { content: string }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        a: ({ node: _node, href, children, ...props }) => {
          const safeHref = safeMarkdownHref(href);
          if (!safeHref) return <span>{children}</span>;
          const external = !safeHref.startsWith("#");
          return (
            <a
              {...props}
              href={safeHref}
              {...(external ? { target: "_blank", rel: "noopener noreferrer" } : {})}
            >
              {children}
            </a>
          );
        },
        img: ({ node: _node, src, alt, ...props }) => {
          const safeSrc = safeMarkdownImageSrc(src);
          if (!safeSrc) {
            return alt ? <span>{alt}</span> : null;
          }
          return <img referrerPolicy="no-referrer" {...props} src={safeSrc} alt={alt ?? ""} />;
        },
      }}
    >
      {content}
    </ReactMarkdown>
  );
}
