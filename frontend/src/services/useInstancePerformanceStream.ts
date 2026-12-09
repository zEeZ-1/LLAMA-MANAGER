import { useEffect, useState } from "react";
import type { InstancePerformance, PerformanceHistoryPoint } from "../types";

type Snapshots = Record<string, InstancePerformance>;
type Histories = Record<string, PerformanceHistoryPoint[]>;
type MonitorState = "connecting" | "stream" | "bridge" | "offline";

export function useInstancePerformanceStream() {
  const [snapshots, setSnapshots] = useState<Snapshots>({});
  const [histories, setHistories] = useState<Histories>({});
  const [state, setState] = useState<MonitorState>("connecting");
  useEffect(() => {
    let stream: EventSource;
    const controller = new AbortController();
    let active = false;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let lastSnapshot: number | undefined;
    let nextConnect = 0;
    let lastFreshAt = 0;
    let reading = false;

    async function readBridge() {
      timer = undefined;
      reading = true;
      try {
        const response = await fetch(
          `/assets/instance-performance.live.json?t=${Date.now()}`,
          {
            cache: "no-store",
            signal: controller.signal,
          },
        );
        if (!response.ok) throw new Error("bridge unavailable");
        const update: {
          at: number;
          snapshots: Snapshots;
          histories?: Histories;
        } = await response.json();
        if (typeof update.at !== "number" || !update.snapshots)
          throw new Error("invalid bridge snapshot");
        if (!active && !disposed) {
          if (lastSnapshot !== update.at) {
            setSnapshots(update.snapshots);
            setHistories(update.histories ?? {});
            lastSnapshot = update.at;
            lastFreshAt = performance.now();
          } else if (performance.now() - lastFreshAt > 3000) {
            throw new Error("bridge snapshot stopped");
          }
          setState("bridge");
        }
      } catch {
        if (!active && !disposed) {
          setState("offline");
          setSnapshots({});
          if (
            stream.readyState === EventSource.CLOSED &&
            Date.now() >= nextConnect
          ) {
            stream.close();
            openStream();
          }
        }
      } finally {
        reading = false;
        if (!active && !disposed) timer = setTimeout(readBridge, 500);
      }
    }

    function openStream() {
      nextConnect = Date.now() + 5000;
      stream = new EventSource("/api/v1/instances/performance/stream");
      stream.onopen = () => {
        active = true;
        lastSnapshot = undefined;
        clearTimeout(timer);
        setState("stream");
      };
      stream.onmessage = (event) => {
        try {
          setSnapshots(JSON.parse(event.data));
        } catch {
          setSnapshots({});
        }
      };
      stream.onerror = () => {
        active = false;
        if (!reading && timer === undefined) timer = setTimeout(readBridge, 0);
      };
    }
    openStream();
    return () => {
      disposed = true;
      clearTimeout(timer);
      controller.abort();
      stream.close();
    };
  }, []);
  return { snapshots, histories, state };
}
