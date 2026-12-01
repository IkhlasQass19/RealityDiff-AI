# Evidence storage and recovery

Use a writable, private asset volume that supports hard links and directory fsync. Every API worker for a deployment must see the same database and volume. The API is the only public route to evidence. Keep the asset directory outside static web roots.

Each comparison encodes its inputs and derived images into a private request directory under `assets/.staging`. It computes the search embedding before opening the history write transaction. Domain errors, unavailable models and encoder failures discard this directory. Reused captures retain their original record and image.

The database transaction inserts the captures, comparison, optional inference cache and a manifest entry in `rd_assets` for every referenced digest. The worker atomically links the staged files into their content-addressed paths and syncs their directories, then commits the database. A simultaneous writer can reuse an identical file. Request cleanup only touches the request's temporary directory. The asset endpoint serves files with a committed manifest entry. On upgrade, the first startup backfills this index from existing captures, comparisons and cache records.

## After an interrupted write

A process or machine failure may leave an abandoned request directory. A stop between linking a file and committing SQL can leave an unreferenced canonical file. These files remain private. A later successful request containing the same bytes can adopt one of these files.

For offline reclamation, stop all producers and API workers that use the volume. Verify you have a consistent backup of the matching database and volume, and that the current schema migration completed. Export the set of committed keys with `SELECT key FROM rd_assets`. Compare it with PNG filenames in the two-hex-digit subdirectories of `assets/`. Each key must contain exactly 64 lowercase hex characters followed by `.png`, and its first two characters must match the directory. Review files absent from the manifest before removing them and clear abandoned request directories under `assets/.staging/`. Preserve every file named by the manifest. If any committed key lacks a file, restore the corresponding image from backup before restarting. Perform the entire reconciliation while writers remain stopped.
