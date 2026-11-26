from contextlib import contextmanager
import csv
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import team_review as review


@contextmanager
def fixture_repo():
    with tempfile.TemporaryDirectory() as directory:
        git = review.Git(Path(directory))
        git.run("init", "-b", "main")
        git.run("config", "user.name", "Test")
        git.run("config", "user.email", "test@example.invalid")
        yield git


def commit(git, name, files):
    for path, content in files.items():
        destination = git.root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            content = content.encode("utf-8")
        destination.write_bytes(content)
    git.run("add", "--all")
    git.run("-c", "commit.gpgsign=false", "commit", "-qm", name)
    return git.text("rev-parse", "HEAD")


class SnapshotTests(unittest.TestCase):
    def test_three_saved_versions_stay_visible_and_compare_with_other_branch(self):
        with fixture_repo() as git:
            paragraph = "论文/问题一.md"
            parameters = "建模/参数.json"
            baseline = commit(git, "draft", {paragraph: "# 问题一\n## 方法\n基准\n", parameters: '{"lag":30}'})
            git.run("switch", "-c", "一号")
            first = commit(git, "问题一 v1", {paragraph: "# 问题一\n## 方法\n方案甲\n", parameters: '{"lag":20}'})
            second = commit(git, "问题一 v2", {paragraph: "# 问题一\n## 方法\n方案乙\n", parameters: '{"lag":25}'})
            third = commit(git, "问题二 v1", {"论文/问题二.md": "# 第二问\n内容\n"})
            git.run("switch", "-c", "三号", baseline)
            other = commit(git, "问题一并行方案", {paragraph: "# 问题一\n## 方法\n方案丙\n", parameters: '{"lag":45}'})
            self.assertEqual(git.commits(baseline, third), [first, second, third])
            candidates = [
                review.Snapshot("一号", first, "问题一 v1", ""),
                review.Snapshot("一号", second, "问题一 v2", ""),
                review.Snapshot("一号", third, "问题二 v1", ""),
                review.Snapshot("三号", other, "问题一并行方案", ""),
            ]
            report = review.render(git, baseline, candidates)
            for expected in ("问题一 v1", "问题一 v2", "问题二 v1", "问题一并行方案",
                             "问题一 / 方法", "建模/参数.json · lag", "30 → 20", "30 → 25", "30 → 45"):
                self.assertIn(expected, report)
            self.assertEqual(git.text("rev-parse", "main"), baseline)

    def test_separate_sections_do_not_turn_into_a_same_area_warning(self):
        with fixture_repo() as git:
            path = "论文.md"
            baseline = commit(git, "draft", {path: "# Q1\n初稿一\n# Q2\n初稿二\n"})
            git.run("switch", "-c", "一号")
            first = commit(git, "Q1", {path: "# Q1\n修改一\n# Q2\n初稿二\n"})
            git.run("switch", "-c", "二号", baseline)
            second = commit(git, "Q2", {path: "# Q1\n初稿一\n# Q2\n修改二\n"})
            result = review.render(git, baseline, [
                review.Snapshot("一号", first, "Q1", ""), review.Snapshot("二号", second, "Q2", ""),
            ])
            self.assertIn("未发现同一处出现不同结果", result)

    def test_code_fences_are_not_paper_headings(self):
        fence = chr(96) * 3
        source = "# Q1\n" + fence + "python\n# pretend\nx = 7\n" + fence + "\n# Q2\nplain\n"
        self.assertEqual(set(review.sections(source, latex=False)), {"Q1", "Q2"})

    def test_data_content_and_manifest_must_agree(self):
        with fixture_repo() as git:
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow(["附件", "归档文件", "SHA-256", "版本"])
            files = {}
            folder = review.SETTINGS["data_directory"]
            for number in range(1, 11):
                name = f"heat{number}.xlsb"
                value = f"sample {number}".encode()
                writer.writerow([number, name, hashlib.sha256(value).hexdigest(), "test"])
                files[f"{folder}/{name}"] = value
            files[review.SETTINGS["data_manifest"]] = buffer.getvalue()
            baseline = commit(git, "trusted files", files)
            changed = commit(git, "data changed", {f"{folder}/heat1.xlsb": "different"})
            self.assertEqual(review.verify_data(git, baseline), 10)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                review.verify_data(git, changed)
            snapshot = review.Snapshot("三号", changed, "新数据", "")
            self.assertIn("数据版本变化", review.render(git, baseline, [snapshot]))


class ReportPermissionsTests(unittest.TestCase):
    def setUp(self):
        self.github = review.GitHub("team/sample", "test-token", "https://api.github.com")

    def test_block_every_write_except_comparison_comments_before_sending(self):
        self.github.opener = Mock()
        for path, method in (
            ("/pulls/7/merge", "PUT"),
            ("/pulls/7", "PATCH"),
            ("/pulls/7/reviews", "POST"),
            ("/pulls", "POST"),
            ("/git/refs/heads/main", "PATCH"),
        ):
            with self.subTest(path=path, method=method):
                with self.assertRaisesRegex(ValueError, "can only write comparison comments"):
                    self.github.request(path, method, {})
        self.github.opener.open.assert_not_called()

    def test_updates_the_bot_comment_and_preserves_team_comments(self):
        comments = [
            {"id": 7, "user": {"login": "member"}, "body": review.MARKER + "\n讨论记录"},
            {"id": 8, "user": {"login": "github-actions[bot]"}, "body": review.MARKER + "\n旧对照"},
        ]
        body = review.MARKER + "\n新对照"
        with patch.object(self.github, "pages", return_value=comments):
            with patch.object(self.github, "request") as write:
                self.github.update_report(1, body)
        write.assert_called_once_with("/issues/comments/8", "PATCH", {"body": body})

    def test_includes_open_proposals_for_all_three_personal_branches(self):
        pulls = [
            {"head": {"ref": branch, "repo": {"full_name": "team/sample"}}}
            for branch in ["一号", "二号", "三号", "other"]
        ]
        pulls.append({"head": {"ref": "一号", "repo": {"full_name": "fork/sample"}}})
        with patch.object(self.github, "pages", return_value=pulls):
            result = self.github.open_proposals()
        self.assertEqual([pull["head"]["ref"] for pull in result], ["一号", "二号", "三号"])


if __name__ == "__main__":
    unittest.main()
