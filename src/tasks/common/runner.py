"""Keep RSL-RL's scalar logging intact and group its terminal output."""
from contextlib import redirect_stdout
from io import StringIO

from mjlab.rl import MjlabOnPolicyRunner


def group_episode_lines(text):
    groups = {"Episode_Reward": [], "Episode_Termination": [], "Episode_Metrics": []}
    lines = []
    start = None
    for line in text.splitlines(keepends=True):
        prefix = line.lstrip().partition("/")[0]
        if prefix in groups:
            if start is None:
                start = len(lines)
            groups[prefix].append(line)
        else:
            lines.append(line)
    if start is None:
        return text
    sections = []
    for prefix, rows in groups.items():
        if rows:
            sections.append(f" {prefix} ".center(80, "-") + "\n")
            sections.extend(sorted(rows, key=str.lstrip))
    lines[start:start] = sections
    return "".join(lines)


class GroupedRunner(MjlabOnPolicyRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        log = self.logger.log

        def grouped_log(*args, **kwargs):
            with redirect_stdout(StringIO()) as stream:
                log(*args, **kwargs)
            print(group_episode_lines(stream.getvalue()), end="", flush=True)

        self.logger.log = grouped_log
