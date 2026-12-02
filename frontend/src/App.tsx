import { useEffect, useState } from "react";
import { BarChart3, Gauge, LayoutDashboard, Search, TrendingUp, Zap } from "lucide-react";
import Overview from "./pages/Overview";
import Exploration from "./pages/Exploration";
import Forecasts from "./pages/Forecasts";
import Comparison from "./pages/Comparison";
import Peaks from "./pages/Peaks";

const PAGES = [
  { id: "overview", label: "Vue d'ensemble", icon: LayoutDashboard, component: Overview },
  { id: "exploration", label: "Exploration des données", icon: Search, component: Exploration },
  { id: "forecasts", label: "Prévisions", icon: TrendingUp, component: Forecasts },
  { id: "comparison", label: "Comparaison des modèles", icon: BarChart3, component: Comparison },
  { id: "peaks", label: "Anticipation des pics", icon: Gauge, component: Peaks },
] as const;

type PageId = (typeof PAGES)[number]["id"];

function currentPage(): PageId {
  const hash = window.location.hash.replace("#/", "").replace("#", "");
  return (PAGES.find((p) => p.id === hash)?.id ?? "overview") as PageId;
}

export default function App() {
  const [page, setPage] = useState<PageId>(currentPage);

  useEffect(() => {
    const onHash = () => setPage(currentPage());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const Active = PAGES.find((p) => p.id === page)!.component;

  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
          <div className="flex items-center gap-2">
            <Zap className="h-5 w-5 text-blue-600" />
            <div>
              <h1 className="text-sm font-semibold text-slate-900">Prévision de la consommation électrique</h1>
              <p className="text-xs text-slate-500">Allemagne · démonstration de prévision historique</p>
            </div>
          </div>
          <nav className="flex flex-wrap gap-1" aria-label="Navigation principale">
            {PAGES.map(({ id, label, icon: Icon }) => (
              <a
                key={id}
                href={`#/${id}`}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm ${
                  page === id ? "bg-blue-50 font-medium text-blue-700" : "text-slate-600 hover:bg-slate-100"
                }`}
              >
                <Icon className="h-4 w-4" />
                {label}
              </a>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-6">
        <Active />
      </main>
      <footer className="mx-auto max-w-7xl px-4 pb-6 text-xs text-slate-400">
        Données : Open Power System Data (ENTSO-E Transparency Platform), charge totale réelle de l'Allemagne, 2015–2020.
      </footer>
    </div>
  );
}
