import os
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import database


class DatabasePostgresTests(unittest.TestCase):
    def test_uses_postgres_connection_settings(self):
        class FakeCursor:
            def execute(self, *args, **kwargs):
                return None

        class FakeConn:
            def cursor(self):
                return FakeCursor()

            def commit(self):
                return None

            def close(self):
                return None

        fake_conn = FakeConn()

        with patch.dict(os.environ, {
            'DATABASE_URL': 'postgresql://user:pass@localhost:5432/recfeed'
        }, clear=False), patch('database.psycopg2.connect', return_value=fake_conn) as connect_mock:
            db = database.Database()

        self.assertEqual(connect_mock.call_args[0][0], 'postgresql://user:pass@localhost:5432/recfeed')
        self.assertTrue(hasattr(db, 'c'))


if __name__ == '__main__':
    unittest.main()
