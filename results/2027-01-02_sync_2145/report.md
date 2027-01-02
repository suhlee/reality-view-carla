# sync 2027-01-02 21:45 KST (sub2)

- Since 15:47 sync (2b4db2a2): X rerun completed arm logs + runner log; AA code/runner/logs; AD (observed memory) code/runner/logs; AC redesign + resume code/runners/logs; Azz code/runner/smoke/arm logs; AE rerun code/runner/logs; AD redo start record (code + runner only); queue snapshot queue_sub2.md + queue_sub2.txt.
- Disk state at fetch: root 549G free, /mnt/hdd 61G free (99% used), consistent with the approved deletions recorded earlier today.
- Running experiment AD redo (started 20:59 KST) was not interrupted; its incomplete outputs and arm logs (memory-only, generation-only, combined in progress) are excluded from this commit. Only its code and runner start record are included.
- Text only; media/data/weights/secrets excluded; hostnames masked.
- Previous branch head verified before push; snapshot paths are new.
