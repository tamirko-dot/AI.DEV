"use client";

import { useTransition } from "react";
import { toggleUserActiveAction, changeUserRoleAction } from "@/app/admin/settings/actions";

export default function UserRow({ user }: { user: { id: string; email: string; full_name: string; role: string; is_active: boolean } }) {
  const [pending, startTransition] = useTransition();

  return (
    <tr className="border-t">
      <td className="p-2">{user.full_name}</td>
      <td className="p-2">{user.email}</td>
      <td className="p-2">
        <select
          defaultValue={user.role}
          disabled={pending}
          onChange={(e) => startTransition(() => changeUserRoleAction(user.id, e.target.value as "admin" | "agent"))}
          className="border rounded px-1 py-0.5 text-sm"
        >
          <option value="agent">נציג</option>
          <option value="admin">אדמין</option>
        </select>
      </td>
      <td className="p-2">
        <button
          disabled={pending}
          onClick={() => startTransition(() => toggleUserActiveAction(user.id, !user.is_active))}
          className={`text-sm underline ${user.is_active ? "text-red-600" : "text-green-700"}`}
        >
          {user.is_active ? "השבתה" : "הפעלה"}
        </button>
      </td>
    </tr>
  );
}
