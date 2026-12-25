-- Release a reservation and apply actual spend.
-- KEYS[1] budget hash
-- ARGV[1] reserved_micro
-- ARGV[2] actual_micro
-- Returns {spent, reserved}

local key = KEYS[1]
local reserved_amt = tonumber(ARGV[1])
local actual = tonumber(ARGV[2])

local spent = tonumber(redis.call('HGET', key, 'spent') or '0')
local reserved = tonumber(redis.call('HGET', key, 'reserved') or '0')

reserved = reserved - reserved_amt
if reserved < 0 then
  reserved = 0
end
spent = spent + actual
if spent < 0 then
  spent = 0
end

redis.call('HSET', key, 'spent', spent, 'reserved', reserved)
return {spent, reserved}
