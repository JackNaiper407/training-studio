import { Link } from "react-router";
import { Notice, PageHead } from "@/components/ui";

/** Screens planned for the second half of build Step 5 (see the prototype for how they'll look). */
export default function Soon({ title, what }: { title: string; what: string }) {
  return (
    <>
      <PageHead title={title} sub={what} />
      <Notice>
        This screen comes in the second half of build Step 5. For now, start and follow training from{" "}
        <Link className="font-semibold underline" to="/train">
          Train
        </Link>{" "}
        and{" "}
        <Link className="font-semibold underline" to="/runs">
          Runs
        </Link>
        .
      </Notice>
    </>
  );
}
