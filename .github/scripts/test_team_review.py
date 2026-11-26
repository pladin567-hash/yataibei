from contextlib import contextmanager
import csv
import hashlib
import io
import os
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


class PromotionTests(unittest.TestCase):
    def setUp(self):
        self.github = Mock()
        self.git = Mock()
        self.sha = "f" * 40
        self.main_sha = "a" * 40
        self.git.has_commit.return_value = True
        self.git.text.return_value = self.main_sha
        self.members = [{"login": name, "permissions": {"push": True}} for name in review.SETTINGS["reviewers"]]
        self.rule = {"type": "pull_request", "parameters": {
            "required_approving_review_count": 3, "dismiss_stale_reviews_on_push": True,
        }}
        self.draft = {"number": 7, "draft": True, "head": {"ref": "三号", "sha": self.sha},
                      "user": {"login": "xxby-cmd"}, "title": "实验"}

    def get_pages(self, path):
        return {"/rules/branches/main": [self.rule], "/collaborators": self.members}[path]

    def test_missing_protection_does_not_close_drafts_or_open_final(self):
        self.github.pages.return_value = []
        with patch.dict(os.environ, {"GITHUB_ACTOR": "xxby-cmd"}):
            with self.assertRaisesRegex(RuntimeError, "needs an active ruleset"):
                review.publish_final(self.git, self.github, "三号", self.sha, True)
        self.github.request.assert_not_called()

    def test_reviewers_are_exactly_the_three_members(self):
        self.members.append({"login": "other", "permissions": {"push": True}})
        self.github.pages.side_effect = self.get_pages
        with self.assertRaisesRegex(RuntimeError, "do not match"):
            review.check_approval_rules(self.github)

    def test_create_reuses_the_personal_branch_and_retains_old_pr(self):
        self.github.pages.side_effect = self.get_pages
        self.github.open_proposals.return_value = [self.draft]
        self.github.request.side_effect = [
            ({"commit": {"sha": self.main_sha}}, ""),
            ({"object": {"sha": self.sha}}, ""),
            ({}, ""),
            ({"number": 8, "head": {"sha": self.sha}, "html_url": "https://example.invalid/pull/8"}, ""),
        ]
        with patch.dict(os.environ, {"GITHUB_ACTOR": "xxby-cmd"}):
            with patch.object(review, "verify_data", return_value=10), patch("builtins.print"):
                review.publish_final(self.git, self.github, "三号", self.sha, True)
        self.github.request.assert_any_call("/pulls/7", "PATCH", {"state": "closed"})
        path, method, body = self.github.request.call_args.args
        self.assertEqual((path, method, body["head"], body["base"]), ("/pulls", "POST", "三号", "main"))
        self.assertIn("#7", body["body"])
        self.assertIn(self.sha, body["body"])

    def test_reopens_draft_if_opening_final_fails(self):
        self.github.pages.side_effect = self.get_pages
        self.github.open_proposals.side_effect = [[self.draft], []]
        self.github.request.side_effect = [
            ({"commit": {"sha": self.main_sha}}, ""),
            ({"object": {"sha": self.sha}}, ""),
            ({}, ""),
            RuntimeError("permission denied"),
            ({}, ""),
        ]
        with patch.dict(os.environ, {"GITHUB_ACTOR": "xxby-cmd"}):
            with patch.object(review, "verify_data", return_value=10):
                with self.assertRaisesRegex(RuntimeError, "permission denied"):
                    review.publish_final(self.git, self.github, "三号", self.sha, True)
        self.github.request.assert_called_with("/pulls/7", "PATCH", {"state": "open"})


if __name__ == "__main__":
    unittest.main()
