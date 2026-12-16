#include "filter.h"
#include <gtest/gtest.h>

TEST(Scalar, PredictionAndJosephUpdate) {
    double x = 2, p = 1, f = 2, q = 1, z = 10, h = 1, r = 5, nis;
    ASSERT_EQ(predict_state(1, &x, &p, &f, &q), 1);
    EXPECT_DOUBLE_EQ(x, 4);
    EXPECT_DOUBLE_EQ(p, 5);
    ASSERT_EQ(correct_state(1, 1, &x, &p, &z, &h, &r, 4, &nis), 1);
    EXPECT_NEAR(x, 7, 1e-12);
    EXPECT_NEAR(p, 2.5, 1e-12);
    EXPECT_NEAR(nis, 3.6, 1e-12);
}
TEST(Scalar, GateAndSingular) {
    double x = 1, p = 2, z = 9, h = 1, r = 1, nis;
    EXPECT_EQ(correct_state(1, 1, &x, &p, &z, &h, &r, 1, &nis), 0);
    EXPECT_DOUBLE_EQ(x, 1);
    EXPECT_DOUBLE_EQ(p, 2);
    p = r = 0;
    EXPECT_EQ(correct_state(1, 1, &x, &p, &z, &h, &r, 1, &nis), -1);
}
