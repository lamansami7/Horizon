import "./style.css";
import { App } from "./ui/app";

const root = document.getElementById("app");
const app = root ? new App() : null;

if (import.meta.env.DEV && app) {
  // Test hook for browser checks in development; not part of the production build.
  (window as unknown as { __horizonApp?: App }).__horizonApp = app;
}
