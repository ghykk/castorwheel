<!--
SPDX-FileCopyrightText: 2026 ghykk

SPDX-License-Identifier: MIT
-->

# Carrying a mirror across an air gap, and knowing what arrived

castorwheel leaves the transfer to you: the mirror is a plain directory, and `zfs send` or `rsync -a` carries it. This page is an optional recipe for the handoff around that transfer. It answers two questions that the tool alone cannot:

- **Who approved this index?** `castorwheel verify` compares files with the hashes on the mirror's own pages. That finds a copy that is damaged or incomplete. It cannot tell an approved mirror from a different one that is just as consistent. That takes a signature, made with whatever your organisation already signs releases with.
- **Is this the generation we meant to import, on top of the one we have?** Each sync that changes something makes a numbered generation, and `current` names the one in use. The recipe writes that number down, signs it, and checks it on arrival.

Nothing here changes how `sync` works, and none of it is required. The steps use `sha256sum`, `find`, `rsync` and, as the example signing tool, `gpg`. Use your own in its place.

## The manifest

One text file records exactly what is being handed over: the generation, the generation the receiving side must already have, every symbolic link with its target, and every file with its SHA-256. Define this once on both sides:

```sh
manifest() {    # manifest DIRECTORY BASE
    ( cd "$1" || exit
      echo "generation $(basename "$(readlink current)")"
      echo "base $2"
      find . -type l | LC_ALL=C sort | while IFS= read -r path; do
          printf 'link %s -> %s\n' "$path" "$(readlink "$path")"
      done
      find . -type f ! -path ./.lock -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum )
}
```

`BASE` is the generation the receiving side serves now, or `none` for a first import. The manifest covers the index pages, the metadata files, the packages and the link targets, so signing it signs all of them. It reads every file once, which for a mirror of tens of gigabytes takes a few minutes.

## On the connected side

1. **Review what changed.** `castorwheel plan` before a sync, or the output of `castorwheel sync` after it, lists the new projects, any package that changed index, and the requirements nothing in the mirror can satisfy. Read those before going on.

2. **Freeze the copy that will travel.** Everything after this step looks at the frozen copy, so a sync that runs meanwhile cannot change what gets checked and signed. A ZFS snapshot does that:

   ```sh
   zfs snapshot tank/mirror@000042
   ```

   Without snapshots, copy while holding the lock that `sync` takes. A sync started during the copy ends at once and changes nothing:

   ```sh
   flock /srv/mirror/.lock rsync -a --delete /srv/mirror/ /media/transfer/mirror/
   ```

3. **Check the frozen copy**, not the mirror it was taken from:

   ```sh
   castorwheel --mirror /media/transfer/mirror verify --hashes --resolve
   ```

   `--mirror` names the directory to check, whatever the configuration file says, and the first line of output repeats it: `Checking /media/transfer/mirror`. With a snapshot, the directory is `/tank/mirror/.zfs/snapshot/000042`. This must exit 0. Read the list of skipped checks too: each is a requirement the upstream index could not serve for one target. Add `--strict` if a skip should stop the export.

4. **Write the manifest from the frozen copy and sign it.** The signature is the approval, so it comes after steps 1 and 3 and is made by the person who did them.

   ```sh
   manifest /media/transfer/mirror 000041 > mirror-000042.manifest
   gpg --detach-sign mirror-000042.manifest
   ```

Send the copy, the manifest, the signature and the configuration file across.

## On the isolated side

Keep each import in a directory of its own and serve through one link, so that switching is a single rename and the previous import stays where it is:

    /srv/mirrors/000041/        the import in use
    /srv/mirrors/000042/        the import being checked
    /srv/mirror -> mirrors/000041

The web server's root is `/srv/mirror/current`.

1. **Check the signature**, with a keyring that holds only keys you trusted before this transfer:

   ```sh
   gpg --verify mirror-000042.manifest.sig mirror-000042.manifest
   ```

2. **Check the generation and its base.** The first two lines of the manifest say what this is. The generation must be the one you were told to expect, and the base must be what you serve now:

   ```sh
   head -n 2 mirror-000042.manifest
   basename "$(readlink /srv/mirror/current)"
   ```

   For a first import the base is `none` and nothing is served yet.

3. **Stage the copy where nothing serves it.** For a first import:

   ```sh
   rsync -a /media/transfer/mirror/ /srv/mirrors/000042/
   ```

   For an update, start from a copy of the import in use made of hard links, which takes no space, and bring it to the new state:

   ```sh
   cp -al /srv/mirrors/000041 /srv/mirrors/000042
   rsync -a --delete /media/transfer/mirror/ /srv/mirrors/000042/
   ```

   Do not give rsync `--inplace`: it would write through the hard links into the import in use.

4. **Check the staged copy**, both ways:

   ```sh
   manifest /srv/mirrors/000042 000041 | cmp - mirror-000042.manifest
   castorwheel --mirror /srv/mirrors/000042 verify --hashes
   ```

   `cmp` is silent when every file and link is exactly what was signed, with nothing missing and nothing added. `castorwheel.toml` is the configuration that came across, and `--mirror` points it at the staged copy. The first line of output must name that directory. `verify` reads the staged copy as a client would: every project the index lists has its pages, and every file a page names is there with the right hash. It needs no network and no uv.

5. **Switch only if every check passed.**

   ```sh
   ln -s mirrors/000042 /srv/mirror.next && mv -T /srv/mirror.next /srv/mirror
   ```

If any check fails, stop. `/srv/mirror` still points at the previous import and clients notice nothing. Remove the staged directory, find out why, and transfer again.

The three examples below were run as written in `/tmp/walk`, on a mirror of two small projects. The configuration file there names the export side's mirror, as `mirror="export"`, and is never edited: `--mirror` alone decides what is checked.

## Example: a first import

The export side holds generation `000001` with two projects, `app` and `lib`:

```console
$ flock export/.lock rsync -a --delete export/ transfer/mirror/
$ castorwheel --mirror transfer/mirror verify --hashes --resolve
Checking /tmp/walk/transfer/mirror
pypi: 2 files checked, 0 problems
uv: 4 checks, 0 failed, 0 skipped
$ manifest transfer/mirror none > mirror-000001.manifest
$ head -n 3 mirror-000001.manifest
generation 000001
base none
link ./current -> generations/000001
$ gpg --detach-sign mirror-000001.manifest
```

On the isolated side nothing is served yet:

```console
$ gpg --verify mirror-000001.manifest.sig mirror-000001.manifest
gpg: Good signature from "Mirror approval (example)" [ultimate]
$ rsync -a transfer/mirror/ mirrors/000001/
$ manifest mirrors/000001 none | cmp - mirror-000001.manifest
$ castorwheel --mirror mirrors/000001 verify --hashes
Checking /tmp/walk/mirrors/000001
pypi: 2 files checked, 0 problems
$ ln -s mirrors/000001 mirror.next && mv -T mirror.next mirror
```

## Example: an update

A later sync added a release of `lib` and switched the export side to generation `000002`. The isolated side serves `000001`, so that is the base:

```console
$ flock export/.lock rsync -a --delete export/ transfer/mirror/
$ castorwheel --mirror transfer/mirror verify --hashes --resolve
Checking /tmp/walk/transfer/mirror
pypi: 3 files checked, 0 problems
uv: 4 checks, 0 failed, 0 skipped
$ manifest transfer/mirror 000001 > mirror-000002.manifest
$ gpg --detach-sign mirror-000002.manifest
```

```console
$ gpg --verify mirror-000002.manifest.sig mirror-000002.manifest
gpg: Good signature from "Mirror approval (example)" [ultimate]
$ head -n 2 mirror-000002.manifest
generation 000002
base 000001
$ basename "$(readlink mirror/current)"
000001
$ cp -al mirrors/000001 mirrors/000002
$ rsync -a --delete transfer/mirror/ mirrors/000002/
$ manifest mirrors/000002 000001 | cmp - mirror-000002.manifest
$ castorwheel --mirror mirrors/000002 verify --hashes
Checking /tmp/walk/mirrors/000002
pypi: 3 files checked, 0 problems
$ ln -s mirrors/000002 mirror.next && mv -T mirror.next mirror
```

## Example: a copy that is incomplete

Here the transfer lost the pages of `lib`. Both checks say so, and the switch is not made:

```console
$ manifest mirrors/000002 000001 | cmp - mirror-000002.manifest
- mirror-000002.manifest differ: char 1421, line 17
$ castorwheel --mirror mirrors/000002 verify --hashes
Checking /tmp/walk/mirrors/000002
pypi: 1 files checked, 2 problems
  pypi/simple/lib/index.json is missing, and the index lists lib
  pypi/simple/lib/index.html is missing, and the index lists lib
$ echo $?
1
```

To see which files differ, compare the two manifests line by line:

```console
$ manifest mirrors/000002 000001 | diff - mirror-000002.manifest
16a17,18
> b2499f9e…  ./generations/000002/pypi/simple/lib/index.html
> e701faac…  ./generations/000002/pypi/simple/lib/index.json
```

A signature that does not verify, a generation other than the one expected, or a base other than the one in use are handled the same way: nothing is switched.

## After a prune

`castorwheel prune --delete` on the export side switches to a new generation and removes files, for example those of a Python version that reached its end of life. It is carried by the same steps as any other change. `rsync -a --delete` removes from the staged copy what was removed at the source, and the manifest lists only what is left, so `cmp` fails if a removed file is still there. The import in use keeps every file until the switch, because the staged copy only held links to them. The space comes back when the directory of the previous import is removed.

## With ZFS

`zfs send` and `zfs receive` replace rsync, and snapshots replace the directories. Receive into a dataset that is never served, check the received snapshot where ZFS shows it, under `.zfs/snapshot/000042` of that dataset, and only then serve it, for example from a clone of that snapshot. An incremental stream already refuses to apply to the wrong base. The `base` line in the manifest states the same thing where a person can read and sign it.
