# Releasing

`frame-check` (in `frame-check-core/`) and `frame-check-lsp` are published to PyPI
together, by `.github/workflows/release.yml`.

## Making a release

1. In a pull request, set the new version in:
    - `version` in `frame-check-core/pyproject.toml`
    - `version` and the `frame-check==` dependency in `frame-check-lsp/pyproject.toml`
    - a `## <version>` section in `CHANGELOG.md`, which becomes the release notes

    Then run `uv lock`. `python scripts/release.py` checks that they agree. The pull
    request also builds both packages and tries them in a clean environment.

2. After merging it, tag that commit on `main`:

    ```sh
    git switch main && git pull
    git tag v0.1.0
    git push origin v0.1.0
    ```

3. Approve the `pypi` and `pypi-lsp` deployments, if they are protected. The
   GitHub release is created after both.

A version can't be uploaded to PyPI twice, even after deleting it. To fix a
release, make a new one.

## Setting it up

This is needed once. No tokens are stored: PyPI trusts the workflow.

1. In the repository settings, under *Environments*, create `pypi` and `pypi-lsp`.
   Add required reviewers to both, or else anyone who can push a tag can publish.
2. On PyPI, under [*Publishing*](https://pypi.org/manage/account/publishing/), add
   two pending publishers for GitHub:

    | | First | Second |
    |---|---|---|
    | PyPI project name | `frame-check` | `frame-check-lsp` |
    | Owner | `frame-check` | `frame-check` |
    | Repository name | `frame-check` | `frame-check` |
    | Workflow name | `release.yml` | `release.yml` |
    | Environment name | `pypi` | `pypi-lsp` |

    They don't reserve the names: that happens with the first release.
