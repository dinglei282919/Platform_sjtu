"""Append-only run journal. The numerical thread enqueues immutable records."""
import json
import queue
from pathlib import Path
from struct import Struct
from threading import Event, Thread


OFFSET = Struct("<Q")


class JournalBarrier(Event):
    error = None


class JournalReader:
    """Closed runs need only their filenames; old unindexed journals remain readable."""
    def __init__(self, root, run):
        self.path = Path(root) / "runs" / f"{run}.jsonl"
        self.index_path = self.path.with_suffix(".offsets")
        self.error = None

    def barrier(self):
        done = JournalBarrier()
        done.error = self.error
        done.set()
        return done

    def samples_between(self, barrier, first, last):
        if not barrier.wait(10):
            raise OSError("读取历史样本超时")
        offset = 0
        if self.index_path.exists():
            with self.index_path.open("rb") as index:
                index.seek((first // 128) * OFFSET.size)
                stored = index.read(OFFSET.size)
                if len(stored) == OFFSET.size:
                    offset = OFFSET.unpack(stored)[0]
        rows = []
        with self.path.open(encoding="utf-8") as stream:
            stream.seek(offset)
            for line in stream:
                row = json.loads(line)
                if row["kind"] == "sample" and row["seq"] >= first:
                    rows.append(row)
                    if row["seq"] >= last:
                        break
        return rows

    def sample_prefix(self, barrier, last):
        """Keep complete, contiguous samples up to the snapshot even after a writer failure."""
        if not barrier.wait(10):
            raise OSError("保存实验记录超时")
        samples = []
        if last >= 0:
            with self.path.open("rb") as stream:
                for line in stream:
                    try:
                        sample = json.loads(line)
                    except (UnicodeError, ValueError):
                        break
                    if sample["kind"] == "sample":
                        if sample["seq"] != len(samples):
                            break
                        samples.append(sample)
                        if sample["seq"] == last:
                            break
        return samples

    def finish_sample_report(self, report, barrier):
        """Finish an immutable export snapshot; faults after this flush belong to later snapshots."""
        last = report["seq"]
        report["records"] = self.sample_prefix(barrier, last)
        durable = len(report["records"]) - 1
        if durable != last or barrier.error:
            report["error"] = report["error"] or barrier.error or "实验记录写入中断"
            report["status"] = "paused"
        if durable != last:
            report["published_seq"] = last
            report["seq"] = durable
            for event in report["audit_events"]:
                if event["last_published_seq"] > durable:
                    # Keep the original live boundary. Only existing samples may anchor the offline timeline.
                    event["seq"] = max(0, durable)
                    event["t"] = round(max(0, durable) * report["sample_min"], 10)
        return report

    def records(self, barrier, seq, event_number):
        if not barrier.wait(10):
            raise RuntimeError("保存实验记录超时")
        if self.error:
            raise OSError(self.error)
        with self.path.open(encoding="utf-8") as inp:
            records = []
            last_seq, last_event = -1, 0
            for line in inp:
                item = json.loads(line)
                records.append(item)
                if item["kind"] == "sample":
                    last_seq = item["seq"]
                else:
                    last_event = item["event_id"]
                if last_seq == seq and last_event == event_number:
                    break
        return records

class Journal(JournalReader):
    def __init__(self, root, run):
        super().__init__(root, run)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("x", encoding="utf-8")
        try:
            self.index = self.index_path.open("xb")
        except OSError:
            self.stream.close()
            self.path.unlink()
            raise
        self.queue = queue.Queue(2048)
        self.thread = Thread(target=self._write, daemon=True, name="cstr-journal")
        self.thread.start()

    def append(self, kind, data):
        if self.error:
            raise OSError(self.error)
        try:
            self.queue.put_nowait((kind, data))
        except queue.Full as exc:
            raise RuntimeError("实验记录缓冲已满") from exc

    def _write(self):
        with self.index as index, self.stream as out:
            while True:
                kind, value = self.queue.get()
                if kind == "close":
                    return
                if kind == "flush":
                    try:
                        out.flush()
                        index.flush()
                    except OSError as exc:
                        self.error = str(exc)
                    value.error = self.error
                    value.set()
                    continue
                if self.error:
                    continue
                try:
                    line = json.dumps({"kind": kind, **value}, ensure_ascii=False, allow_nan=False)+"\n"
                    offset = out.tell() if kind == "sample" and value["seq"] % 128 == 0 else None
                    out.write(line)
                    if offset is not None:
                        index.write(OFFSET.pack(offset))
                except (OSError, ValueError) as exc:
                    self.error = str(exc)

    def barrier(self):
        done = JournalBarrier()
        if self.thread.is_alive():
            self.queue.put(("flush", done))
        else:
            done.error = self.error
            done.set()
        return done

    def close(self):
        if self.thread.is_alive():
            self.queue.put(("close", None))
            self.thread.join()

    def discard(self):
        """Remove an unused journal after its run could not be registered."""
        self.close()
        self.path.unlink()
        self.index_path.unlink()
