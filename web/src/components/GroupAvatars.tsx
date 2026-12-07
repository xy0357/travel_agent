import { useId } from "react";

function renderUserTravelerPortrait() {
  return (
    <>
      <rect width="64" height="64" fill="#ddf0ff" />
      <circle cx="52" cy="14" r="14" fill="#ffffff" fillOpacity="0.34" />
      <path d="M12 64 C13 51, 21 47, 32 47 C43 47, 51 51, 52 64 Z" fill="#2563eb" />
      <rect x="27.5" y="42" width="9" height="8" rx="4" fill="#fcd8be" />
      <path d="M27.5 44.5 Q32 47.5 36.5 44.5 L36.5 42.5 L27.5 42.5 Z" fill="#f1bfa0" />
      <circle cx="18" cy="34" r="3.2" fill="#fcd8be" />
      <circle cx="46" cy="34" r="3.2" fill="#fcd8be" />
      <rect x="18.5" y="20" width="27" height="25.5" rx="13" fill="#fcd8be" />
      <ellipse cx="23.5" cy="37" rx="2.6" ry="1.4" fill="#fca5a5" fillOpacity="0.6" />
      <ellipse cx="40.5" cy="37" rx="2.6" ry="1.4" fill="#fca5a5" fillOpacity="0.6" />
      <circle cx="26.5" cy="33" r="2.1" fill="#1e293b" />
      <circle cx="37.5" cy="33" r="2.1" fill="#1e293b" />
      <circle cx="27.2" cy="32.3" r="0.7" fill="#ffffff" />
      <circle cx="38.2" cy="32.3" r="0.7" fill="#ffffff" />
      <path d="M28.5 39 Q32 41.8 35.5 39" fill="none" stroke="#b46950" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M19 30 C21 25, 26 24, 32 24 C38 24, 43 25, 45 30 C41 27, 23 27, 19 30 Z" fill="#3b2820" />
      <path d="M17 26 C18 15, 25 11, 33 11 C41 11, 46 16, 47 26 Z" fill="#f97316" />
      <path d="M27 11.5 C31 11, 36 12, 38 25 L27 25 Z" fill="#fb923c" />
      <path d="M16 25.5 C26 23, 40 23, 52 26.5 C46 28.5, 26 28, 16 25.5 Z" fill="#ea580c" />
      <rect x="20" y="47" width="4" height="17" rx="1.5" fill="#ea580c" />
      <rect x="40" y="47" width="4" height="17" rx="1.5" fill="#ea580c" />
    </>
  );
}

function renderPersonaOfficialIcon(persona: string, gradId: string) {
  if (persona === "12306") {
    return (
      <>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#2684ff" />
            <stop offset="100%" stopColor="#0a4db8" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#${gradId})`} />
        {/* Official China Railway "工人" Emblem inside crisp white medallion */}
        <circle cx="32" cy="23.5" r="15.5" fill="#ffffff" />
        <path
          d="M21.2 26.8 A 11.2 11.2 0 1 1 42.8 26.8"
          fill="none"
          stroke="#e60012"
          strokeWidth="2.5"
          strokeLinecap="round"
        />
        <path d="M27.2 21.5 C27.2 17.5, 36.8 17.5, 36.8 21.5 L35.2 23.6 L28.8 23.6 Z" fill="#e60012" />
        <circle cx="32" cy="20.2" r="1.45" fill="#ffffff" />
        <rect x="24.2" y="25.2" width="15.6" height="2.2" fill="#e60012" />
        <rect x="30.6" y="27.2" width="2.8" height="4.2" fill="#e60012" />
        <rect x="22.8" y="31.2" width="18.4" height="2.3" rx="0.8" fill="#e60012" />
        <text
          x="32"
          y="54.5"
          textAnchor="middle"
          fill="#ffffff"
          fontFamily="-apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif"
          fontSize="14.8"
          fontWeight="800"
          letterSpacing="-0.3"
        >
          12306
        </text>
      </>
    );
  }

  if (persona === "高德地图") {
    return (
      <>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#2082ff" />
            <stop offset="100%" stopColor="#004ed4" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#${gradId})`} />
        {/* Official Amap Paper Airplane mark */}
        <path d="M11 30.5 L51 12.5 L29.5 36.5 Z" fill="#ffffff" />
        <path d="M29.5 36.5 L51 12.5 L42.5 50.5 Z" fill="#e8f3ff" />
        <path d="M29.5 36.5 L51 12.5 L32.5 43.2 L26.5 49.5 Z" fill="#82b8ff" />
        <polygon points="32.5,43.2 38.2,45.8 26.5,49.5" fill="#5294f7" />
        <circle cx="17.5" cy="46.5" r="3.4" fill="#ff6b35" />
      </>
    );
  }

  if (persona === "小红书") {
    return (
      <>
        <rect width="64" height="64" fill="#ff2442" />
        <text
          x="32"
          y="38.5"
          textAnchor="middle"
          fill="#ffffff"
          fontFamily="'PingFang SC', 'Microsoft YaHei', 'Hiragino Sans GB', sans-serif"
          fontSize="17"
          fontWeight="800"
          letterSpacing="-0.6"
        >
          小红书
        </text>
      </>
    );
  }

  if (persona === "点点") {
    return (
      <>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#ff5733" />
            <stop offset="100%" stopColor="#ff9f1a" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#${gradId})`} />
        {/* Diandian AI Assistant rounded speech bubble with signature dual dots */}
        <path
          d="M15 24 C15 15.8, 21.8 11, 32 11 C42.2 11, 49 15.8, 49 24 C49 32.2, 42.2 37.5, 32 37.5 L23 37.5 L16.5 43.2 L18.2 35.8 C16.1 33, 15 28.8, 15 24 Z"
          fill="#ffffff"
        />
        <rect x="24" y="21.5" width="4.4" height="6.2" rx="2.2" fill="#1f2937" />
        <rect x="35.6" y="21.5" width="4.4" height="6.2" rx="2.2" fill="#1f2937" />
        <text
          x="32"
          y="55.5"
          textAnchor="middle"
          fill="#ffffff"
          fontFamily="'PingFang SC', 'Microsoft YaHei', sans-serif"
          fontSize="11.5"
          fontWeight="700"
          letterSpacing="0.8"
        >
          点点
        </text>
      </>
    );
  }

  if (persona === "攻略搜索") {
    return (
      <>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#2b75f5" />
            <stop offset="100%" stopColor="#1247b8" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#${gradId})`} />
        <rect x="16" y="14" width="32" height="36" rx="5" fill="#ffffff" fillOpacity="0.96" />
        <line x1="22" y1="23" x2="40" y2="23" stroke="#1b56d1" strokeWidth="2.6" strokeLinecap="round" />
        <line x1="22" y1="31" x2="36" y2="31" stroke="#5b8def" strokeWidth="2.4" strokeLinecap="round" />
        <line x1="22" y1="39" x2="33" y2="39" stroke="#5b8def" strokeWidth="2.4" strokeLinecap="round" />
        <circle cx="43.5" cy="40.5" r="7.5" fill="#f59e0b" />
        <path d="M40.5 40.5 L42.7 42.6 L46.8 38.4" fill="none" stroke="#ffffff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      </>
    );
  }

  if (persona === "飞猪旅行") {
    return (
      <>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#ffca28" />
            <stop offset="100%" stopColor="#f59e0b" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#${gradId})`} />
        <circle cx="32" cy="30" r="15.5" fill="#ffffff" fillOpacity="0.96" />
        <path d="M22 33 L42 23 L35 39 L31.5 34 Z" fill="#d97706" />
        <text
          x="32"
          y="56"
          textAnchor="middle"
          fill="#ffffff"
          fontFamily="'PingFang SC', 'Microsoft YaHei', sans-serif"
          fontSize="11"
          fontWeight="800"
        >
          飞猪
        </text>
      </>
    );
  }

  if (persona === "气象") {
    return (
      <>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#2fb4ff" />
            <stop offset="100%" stopColor="#0a6ad6" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#${gradId})`} />
        <circle cx="42" cy="23.5" r="10.5" fill="#ffd43b" />
        <path
          d="M19 46.5 C13.5 46.5, 10 42.5, 10 37.5 C10 32.8, 13.5 29.2, 18.1 28.7 C19.8 22.8, 25.1 19, 31.2 19 C38.5 19, 44.3 24.6, 44.7 31.8 C48.9 32.3, 52 35.6, 52 39.8 C52 43.8, 48.6 46.5, 44.2 46.5 Z"
          fill="#ffffff"
        />
      </>
    );
  }

  if (persona === "本地模型") {
    return (
      <>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#6348fa" />
            <stop offset="100%" stopColor="#3b23c9" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#${gradId})`} />
        <polygon
          points="32,12 49,22 49,42 32,52 15,42 15,22"
          fill="none"
          stroke="#ffffff"
          strokeOpacity="0.85"
          strokeWidth="2.6"
          strokeLinejoin="round"
        />
        <path
          d="M32 18.5 L35.8 28.2 L45.5 32 L35.8 35.8 L32 45.5 L28.2 35.8 L18.5 32 L28.2 28.2 Z"
          fill="#ffffff"
        />
        <circle cx="32" cy="32" r="2.6" fill="#4f35e6" />
      </>
    );
  }

  if (persona === "旅程助手") {
    return (
      <>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#2e65e8" />
            <stop offset="100%" stopColor="#163c9e" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#${gradId})`} />
        <circle cx="32" cy="32" r="19" fill="none" stroke="#ffffff" strokeWidth="3.2" />
        <polygon points="41.5,22.5 35.5,35.5 28.5,28.5" fill="#ffffff" />
        <polygon points="22.5,41.5 28.5,28.5 35.5,35.5" fill="#fdba74" />
        <circle cx="32" cy="32" r="2.5" fill="#1e40af" />
      </>
    );
  }

  if (persona === "校验器") {
    return (
      <>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#09c964" />
            <stop offset="100%" stopColor="#059e4e" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#${gradId})`} />
        <path
          d="M32 13 L48 19.5 L48 33.5 C48 43.2, 41 49.5, 32 53 C23 49.5, 16 43.2, 16 33.5 L16 19.5 Z"
          fill="#ffffff"
        />
        <path
          d="M24.8 32.8 L29.8 38 L39.8 26.8"
          fill="none"
          stroke="#07c160"
          strokeWidth="3.8"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </>
    );
  }

  if (persona === "航班查询") {
    return (
      <>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#1d85ff" />
            <stop offset="100%" stopColor="#0c4dc4" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#${gradId})`} />
        <path
          d="M49.5 16.5 L39 24.5 L43 44.5 L37.5 47 L30.5 31.5 L22.5 37.5 L24 44.5 L19.8 47 L16.2 38.5 L11.5 35 L14.2 31 L20.8 32.5 L27 24.5 L13.5 18.5 L17 13.5 L34.5 18.5 L44.5 11.5 C47.2 9.8, 51.2 13.8, 49.5 16.5 Z"
          fill="#ffffff"
        />
      </>
    );
  }

  if (persona === "住宿查询") {
    return (
      <>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#3b66f5" />
            <stop offset="100%" stopColor="#1f3ca8" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#${gradId})`} />
        <rect x="17" y="15" width="30" height="35" rx="3" fill="#ffffff" />
        <rect x="22" y="21" width="6" height="5" rx="1" fill="#3b66f5" />
        <rect x="36" y="21" width="6" height="5" rx="1" fill="#3b66f5" />
        <rect x="22" y="30" width="6" height="5" rx="1" fill="#3b66f5" />
        <rect x="36" y="30" width="6" height="5" rx="1" fill="#3b66f5" />
        <rect x="28" y="39" width="8" height="11" rx="1" fill="#f97316" />
      </>
    );
  }

  // Fallback for 调度助手 / 资料服务
  return (
    <>
      <defs>
        <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#4f6d96" />
          <stop offset="100%" stopColor="#2f4668" />
        </linearGradient>
      </defs>
      <rect width="64" height="64" fill={`url(#${gradId})`} />
      <circle cx="22" cy="24" r="5" fill="#ffffff" />
      <circle cx="43" cy="24" r="5" fill="#fdba74" />
      <circle cx="32.5" cy="43" r="5" fill="#ffffff" />
      <path d="M22 24 L43 24 L32.5 43 Z" fill="none" stroke="#ffffff" strokeOpacity="0.85" strokeWidth="2.6" strokeLinejoin="round" />
    </>
  );
}

export function GroupMemberAvatar({
  persona,
  className = "group-bot-avatar",
}: {
  persona: string;
  className?: string;
}) {
  const uid = useId().replace(/:/g, "");
  const gradId = `wx-icon-${uid}`;

  return (
    <span className={className} aria-hidden="true" data-avatar-persona={persona}>
      <svg
        className="wx-avatar-svg"
        viewBox="0 0 64 64"
        role="presentation"
        focusable="false"
      >
        {persona === "我" ? renderUserTravelerPortrait() : renderPersonaOfficialIcon(persona, gradId)}
      </svg>
    </span>
  );
}
