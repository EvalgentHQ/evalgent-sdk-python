# Releasing

How the SDK goes public, then how each release ships. Nothing here has been run yet: every step
below is done by hand, by someone with admin rights on the GitHub organization and on PyPI.

## Once: the public repository, with a fresh history

The private repository's history is not published: its commits carry a personal author address
and internal notes. The public repository starts from one squashed commit of this tree.

1. **Pick the company identity** the public history is authored by, e.g.
   `Evalgent <engineering@evalgent.com>` (placeholder: confirm the address exists and is
   monitored).
2. **Create the public repository** on GitHub, empty (no README, licence or .gitignore), e.g.
   `EvalgentHQ/evalgent-sdk-python` or a new name if the private one keeps its name.
   Settings: Issues on, wiki off, "Require approval for all outside collaborators" on for
   Actions, branch protection on `main` (PR + passing `ci`), secret scanning and push protection
   on, Dependabot alerts and security updates on, private vulnerability reporting on.
3. **Make the squashed commit** from a reviewed checkout of this branch, in a new directory, so
   no old object can leak:

   ```bash
   git clone --no-local <private-repo> sdk-export && cd sdk-export
   git checkout <reviewed commit>
   rm -rf .git
   git init -b main
   git add .
   GIT_AUTHOR_NAME="Evalgent" GIT_AUTHOR_EMAIL="engineering@evalgent.com" \
   GIT_COMMITTER_NAME="Evalgent" GIT_COMMITTER_EMAIL="engineering@evalgent.com" \
     git commit -m "Evalgent SDK for Python 0.1.0b4"
   git log --format='%an <%ae> | %cn <%ce>'   # one line, the company identity only
   ```

   Before pushing, check the tree once more:

   ```bash
   grep -rnEi "railway|gmail|D-[0-9]{3}|ONB-|SDK-[0-9]|EVALGENT_SDK_TOKEN" . --exclude-dir=.git --exclude=uv.lock
   ```

4. **Push** `main` to the public repository, then tag the release (`git tag v0.1.0b4`;
   push the tag only after PyPI is set up, step 6, since the tag triggers `release.yml`).
5. **Archive the private repository** (read-only) once the public one is live, and revoke the
   read-only install tokens customers were given for it.

## Once: PyPI

6. **Claim the names** on PyPI under an organization account (not a personal one), with 2FA on
   every owner:
   - `evalgent-sdk`: the package.
   - `evalgent`: a placeholder, so nobody else takes it. Publish a minimal `0.0.0` that only
     points to `evalgent-sdk` (README + empty module), or reserve it with a pending publisher
     and publish later.
   PyPI already treats `evalgent_sdk` and `evalgent.sdk` as `evalgent-sdk`, so only distinct
   names (e.g. `evalgent-python`) would need claiming too.
7. **Configure Trusted Publishing** for `evalgent-sdk` (PyPI > project > Publishing, or a
   "pending publisher" before the first upload): owner and repository of the public repo,
   workflow `release.yml`, environment `pypi`. No API token is created or stored.
8. **Create the `pypi` environment** in the public repository (Settings > Environments), limited
   to tags `v*`, with a required reviewer if each upload should be approved.

## Every release

1. Update `version` in `pyproject.toml` and `src/evalgent_sdk/_version.py`, and add the release
   to `CHANGELOG.md`.
2. Merge to `main` with `ci` passing (checks, audit, and the compatibility matrix).
3. Tag `vX.Y.Z` (or `vX.Y.ZbN`) on that commit and push the tag. `release.yml` checks the tag
   matches the version, builds the sdist and wheel, checks they contain only the package, and
   publishes with Trusted Publishing.
4. Create the GitHub release from the tag, with the changelog entry.

## Before the first public release

- Pin the GitHub Actions in `.github/workflows/` to commit SHAs (the list is at the top of
  `ci.yml`).
- Confirm the licence (Apache-2.0 is set; MIT is the alternative) and the NOTICE copyright line.
