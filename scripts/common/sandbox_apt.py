"""Repoint EOL Debian apt sources inside task sandboxes to archive.debian.org.

Debian 11 (bullseye) reached LTS end-of-life on 2026-08-31. Its release metadata
still responds on deb.debian.org/debian-security, while packages under pool/
return HTTP 404, breaking Harbor's `apt-get update && apt-get install` agent
setup step on bullseye task images (such as Terminal-Bench 2's qemu-alpine-ssh
and qemu-startup).

Running FIX_EOL_APT_SOURCES_COMMAND as root right after sandbox startup repoints
bullseye's deb.debian.org / security.debian.org entries to archive.debian.org
and disables Valid-Until checks. Active Debian releases (bookworm, trixie, ...)
and non-Debian images are untouched.
"""

from __future__ import annotations

import shlex


def fix_eol_apt_sources_command(etc_dir: str = "/etc") -> str:
    """POSIX sh command that rewrites EOL Debian bullseye apt sources under `etc_dir`."""
    q_etc = shlex.quote(etc_dir)
    os_release = f"{q_etc}/os-release"
    apt_dir = f"{q_etc}/apt"
    return (
        f"if [ -r {os_release} ] "
        f"&& grep -Eq '^ID=\"?debian\"?$' {os_release} "
        f"&& grep -Eq '^VERSION_CODENAME=\"?bullseye\"?$' {os_release}; then "
        f"for f in {apt_dir}/sources.list {apt_dir}/sources.list.d/*.list {apt_dir}/sources.list.d/*.sources; do "
        '[ -f "$f" ] || continue; '
        'grep -Eq \'(deb|security)\\.debian\\.org/\' "$f" || continue; '
        'tmp="$f.tmp.$$"; '
        "sed "
        "-e 's|http://deb\\.debian\\.org/|http://archive.debian.org/|g' "
        "-e 's|https://deb\\.debian\\.org/|http://archive.debian.org/|g' "
        "-e 's|http://security\\.debian\\.org/|http://archive.debian.org/|g' "
        "-e 's|https://security\\.debian\\.org/|http://archive.debian.org/|g' "
        '"$f" > "$tmp" && mv "$tmp" "$f" || { rm -f "$tmp"; exit 1; }; '
        "done; "
        f"mkdir -p {apt_dir}/apt.conf.d && "
        f"printf 'Acquire::Check-Valid-Until \"false\";\\n' > {apt_dir}/apt.conf.d/99archive-no-valid-until; "
        "fi"
    )


FIX_EOL_APT_SOURCES_COMMAND = fix_eol_apt_sources_command()
