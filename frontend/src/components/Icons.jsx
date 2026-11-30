import React from "react";

export function BrandMark({ className = "h-7 w-7" }) {
  return (
    <div
      className={`${className} flex shrink-0 items-center justify-center rounded-md bg-blue-700 text-white shadow-sm`}
    >
      <svg viewBox="0 0 24 24" fill="none" className="h-4 w-4" stroke="currentColor" strokeWidth="2.1">
        <path strokeLinecap="round" strokeLinejoin="round" d="M4 19h16M7 15l4-5 3 3 5-7" />
        <circle cx="19" cy="6" r="1.4" fill="currentColor" stroke="none" />
      </svg>
    </div>
  );
}

export function NavIcon({ name, className = "h-4 w-4" }) {
  const props = {
    viewBox: "0 0 20 20",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: "1.6",
    strokeLinecap: "round",
    strokeLinejoin: "round",
    className: `${className} shrink-0`,
  };

  switch (name) {
    case "overview":
      return (
        <svg {...props}>
          <rect x="3" y="3" width="6" height="6" rx="1.2" />
          <rect x="11" y="3" width="6" height="6" rx="1.2" />
          <rect x="3" y="11" width="6" height="6" rx="1.2" />
          <rect x="11" y="11" width="6" height="6" rx="1.2" />
        </svg>
      );
    case "datasets":
      return (
        <svg {...props}>
          <ellipse cx="10" cy="5.5" rx="6.5" ry="2.5" />
          <path d="M3.5 5.5v9c0 1.4 2.9 2.5 6.5 2.5s6.5-1.1 6.5-2.5v-9" />
          <path d="M3.5 10c0 1.4 2.9 2.5 6.5 2.5s6.5-1.1 6.5-2.5" />
        </svg>
      );
    case "ml":
      return (
        <svg {...props}>
          <path d="M10 2.5l6.5 3.7v7.6L10 17.5l-6.5-3.7V6.2L10 2.5z" />
          <path d="M10 10v7.5M10 10l6.5-3.8M10 10L3.5 6.2" />
        </svg>
      );
    case "ab_test":
      return (
        <svg {...props}>
          <path d="M6 3v14M14 3v14M3 8h6M11 12h6" />
        </svg>
      );
    case "sequential":
      return (
        <svg {...props}>
          <path d="M3 15.5l4-4 3.5 2.5 6.5-8" />
          <path d="M3 5.5h14" strokeDasharray="2.5 2.5" />
        </svg>
      );
    case "bandit":
      return (
        <svg {...props}>
          <path d="M4 16V9M10 16V4M16 16v-5" />
          <circle cx="10" cy="4" r="1.3" fill="currentColor" stroke="none" />
        </svg>
      );
    case "analyst":
      return (
        <svg {...props}>
          <path d="M4 5.5A2.5 2.5 0 016.5 3h7A2.5 2.5 0 0116 5.5v5A2.5 2.5 0 0113.5 13H8l-4 3.5V5.5z" />
          <path d="M7.5 7.5h5M7.5 10h3" />
        </svg>
      );
    case "history":
      return (
        <svg {...props}>
          <circle cx="10" cy="10" r="6.5" />
          <path d="M10 6.5v3.8l2.5 1.5" />
        </svg>
      );
    case "settings":
      return (
        <svg {...props}>
          <circle cx="10" cy="10" r="2.5" />
          <path d="M10 2.8v1.6M10 15.6v1.6M2.8 10h1.6M15.6 10h1.6M4.9 4.9l1.1 1.1M14 14l1.1 1.1M15.1 4.9L14 6M6 14l-1.1 1.1" />
        </svg>
      );
    default:
      return null;
  }
}

export function CollapseIcon({ collapsed, className = "h-4 w-4" }) {
  return (
    <svg
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
    >
      {collapsed ? (
        <path d="M7 5l5 5-5 5M14 4v12" />
      ) : (
        <path d="M13 5l-5 5 5 5M6 4v12" />
      )}
    </svg>
  );
}

export function MenuIcon({ className = "h-5 w-5" }) {
  return (
    <svg
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      className={className}
    >
      <path d="M3 5.5h14M3 10h14M3 14.5h14" />
    </svg>
  );
}
