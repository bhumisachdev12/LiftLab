import React, { useEffect, useState } from "react";
import App from "./App";
import LandingPage from "./pages/LandingPage";

const TAB_ROUTES = {
  "/app": "overview",
  "/overview": "overview",
  "/datasets": "datasets",
  "/ml": "ml",
  "/ab-test": "ab_test",
  "/sequential": "sequential",
  "/bandit": "bandit",
  "/history": "history",
  "/settings": "settings",
};

function isLandingPath(pathname) {
  return pathname === "/" || pathname === "";
}

export default function RootRouter() {
  const [pathname, setPathname] = useState(() =>
    typeof window !== "undefined" ? window.location.pathname : "/"
  );

  useEffect(() => {
    const onPopState = () => {
      setPathname(window.location.pathname);
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const navigateTo = (targetPath) => {
    if (typeof window !== "undefined" && window.location.pathname !== targetPath) {
      window.history.pushState({}, "", targetPath);
      window.scrollTo(0, 0);
    }
    setPathname(targetPath);
  };

  if (isLandingPath(pathname)) {
    return <LandingPage onEnterApp={() => navigateTo("/app")} />;
  }

  const initialTab = TAB_ROUTES[pathname] || "overview";
  return <App initialTab={initialTab} />;
}
