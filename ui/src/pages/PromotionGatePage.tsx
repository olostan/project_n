/** Project N V2: read-only, unvalidated legacy checkpoint registry. */

import React, { useCallback, useEffect, useState } from "react";
import { FileCheck, RefreshCw } from "lucide-react";
import { fetchModelCheckpoints } from "../api/modelsApi";
import { ModelCheckpoint } from "../types/models";
import { Button } from "../components/common/Button";

export const PromotionGatePage: React.FC = () => {
  const [checkpoints, setCheckpoints] = useState<ModelCheckpoint[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);

  const loadCheckpoints = useCallback(async () => {
    setLoading(true);
    setError(false);
    try {
      const res = await fetchModelCheckpoints();
      setCheckpoints(res.checkpoints);
    } catch {
      setCheckpoints([]);
      setError(true);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCheckpoints();
  }, [loadCheckpoints]);

  return (
    <section className="flex flex-col gap-5 max-w-5xl mx-auto p-4 sm:p-6 text-slate-100">
      <div className="flex items-center justify-between">
        <h2 className="flex items-center gap-2 text-base font-semibold">
          <FileCheck className="w-5 h-5 text-sky-400" />
          Research checkpoint registry
        </h2>
        <Button variant="ghost" size="sm" onClick={loadCheckpoints} loading={loading} title="Refresh">
          <RefreshCw className="w-3.5 h-3.5" />
        </Button>
      </div>
      <p className="p-4 rounded-lg border border-amber-800 text-amber-200 text-sm">
        All legacy checkpoints are unvalidated for Project N 2.0. Activation and
        rollback are disabled. Previously recorded metrics do not establish candidate
        performance, clinical safety, or readiness.
      </p>
      {error && <p role="alert">Unable to load the checkpoint registry.</p>}
      {!error && !loading && checkpoints.length === 0 && <p>No research checkpoints registered.</p>}
      {checkpoints.map((checkpoint) => (
        <article key={checkpoint.id} className="p-4 rounded-lg border border-slate-800">
          <h3 className="font-mono">{checkpoint.id}</h3>
          <p className="text-sm text-slate-400">Dataset: {checkpoint.dataset_version}</p>
          <p className="text-sm text-amber-200">V2 evaluation unavailable</p>
        </article>
      ))}
    </section>
  );
};
