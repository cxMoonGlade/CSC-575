# Fixed-source availability

6 December 2026. Acquisition remains incomplete: **83 of 210 files** are verified (82 Klangio and one IDMT); 127 IDMT files are missing. The fixed-range recovery ended after three HTTP 504 responses, with no response-body bytes, range cache or new audio. Confirmation inference has not run.

| Process | Requests | Process wall time (s) |
| --- | ---: | ---: |
| Original member acquisition, four workers | 101 GET | 353.33 |
| Original member acquisition, one worker | 6 GET | 362.77 |
| Fixed contiguous-range recovery | 3 GET | 191.87 |
| Route diagnostic | 3 HEAD | 35.41 |

The acquisition process-wall sum is 907.97 seconds. The HEAD diagnostic overlapped the first process and is recorded separately. Archived logs are counted once; complete costs and 441 verified input hashes are retained in the [availability audit](../../../results/whole_change/source_availability_2026-12-06/run.json).

The selection, method and both source freezes remain unchanged. The fixed comparison still requires the missing material, so the scientific goal remains unresolved pending source availability.
