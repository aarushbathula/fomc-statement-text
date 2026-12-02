# FRASER 1994-1999 FOMC statements (history only)

`meetings_1994_1999.csv` lists every FOMC meeting and telephone conference that
FRASER (St. Louis Fed) shows for 1994-1999 under title 677, "Federal Open Market
Committee Meeting Minutes, Transcripts, and Other Documents". It gives the item
id, the label as shown, kind (meeting = scheduled, telephone conference =
unscheduled), the last day, and the statement file attached to the item (blank
when there is none).

The list was transcribed from
https://fraser.stlouisfed.org/title/federal-open-market-committee-meeting-minutes-transcripts-documents-677?browse=1990s
and each item's metadata (`metadata.php?type=item&id=<id>&json=1`) on 2026-11-26.

`make fetch` runs `scripts/fetch_fraser.py`. It downloads each statement's text
version from
https://fraser.stlouisfed.org/files/text/historical/FOMC/meetingdocuments/<file>.txt
into `statements/<YYYY-MM-DD>.txt`, and logs the URL, HTTP status, byte count,
sha256 and fetch time in `download_log.csv`. The texts are git-ignored, following
the parent repo's rule against committing raw data. The manifest and the log are
committed.
