-- What the public site has answered (api/limits.py): its daily limits and its credit limit outlive the instance, which is
-- thrown away whenever nobody is asking.

CREATE TABLE usage (
    day        date              NOT NULL,          -- UTC
    visitor    text              NOT NULL,          -- a keyed hash of the address, different every day
    questions  integer           NOT NULL DEFAULT 0,
    cost_usd   double precision  NOT NULL DEFAULT 0,
    PRIMARY KEY (day, visitor)
);
